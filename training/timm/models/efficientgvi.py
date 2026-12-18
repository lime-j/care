import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# import torch.nn.modules.normalization.RMSNorm as RMSNorm
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.layers import SqueezeExcite, trunc_normal_
from .helpers import build_model_with_cfg
from .registry import register_model



def _cfg(url: str = '', **kwargs):
    return {
        'url': url,
        'num_classes': 1000,
        'input_size': (3, 224, 224),
        'pool_size': None,
        'crop_pct': 0.9,
        'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN,
        'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'patch_embed.conv.0.conv',
        'classifier': 'heads.3',
        **kwargs,
    }


default_cfgs = dict(
    efficientvim_m1=_cfg(),
    efficientvim_m2=_cfg(),
    efficientvim_m3=_cfg(),
    efficientvim_m4=_cfg(),
)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GatedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=True):
        super().__init__()

        # Standard Config
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # 1. Define Shapes
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        weight_shape = (out_channels, in_channels // groups, *self.kernel_size)

        # 2. Define Learnable Parameters (The "Source")
        self.p1 = nn.Parameter(torch.Tensor(*weight_shape))
        self.p2 = nn.Parameter(torch.Tensor(*weight_shape))
        self.p3 = nn.Parameter(torch.Tensor(*weight_shape))


        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # 3. Define the Buffer (The "Shadow" / Effective Weight)
        # register_buffer adds it to state_dict but excludes it from model.parameters()
        self.register_buffer('weight', torch.zeros(*weight_shape))

        self.reset_parameters()

    def reset_parameters(self):
        # 1. Calculate Fan-In
        # fan_in is the number of input units connected to an output unit
        # shape is (out, in/groups, k, k)
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.p1)

        # 2. Define the Variance Budget
        # For an input N(0,1) to keep output N(0,1), the weight variance
        # should be 1/fan_in (assuming linear activation for the conv itself).
        # We split this budget: 50% to P3, 50% to Gated Path.
        total_var = 1.0 / fan_in

        # === Initialize P3 (Direct Branch) ===
        # We want Var(P3) = 0.5 * total_var
        # Uniform distribution bound b = sqrt(3 * variance)
        # b = sqrt(3 * 0.5 / fan_in)
        p3_bound = math.sqrt(1.5 / fan_in)
        nn.init.uniform_(self.p3, -p3_bound, p3_bound)

        # === Initialize P1 & P2 (Gated Branch) ===
        # We want Var(P1 * GELU(P2)) ≈ 0.5 * total_var

        # Assumption: If P2 is initialized with standard Kaiming,
        # GELU(P2) acts similar to ReLU, effectively cutting variance in half.
        # E[GELU(P2)^2] ≈ 0.5

        # Therefore: Var(P1) * 0.5 = 0.5 * total_var
        # -> Var(P1) = total_var
        # So P1 gets standard Kaiming initialization (Full variance).
        p1_bound = math.sqrt(3.0 / fan_in)
        nn.init.uniform_(self.p1, -p1_bound, p1_bound)

        # P2 acts as the Gate controller.
        # Standard Kaiming ensures it has enough variance to open/close gates.
        nn.init.uniform_(self.p2, -p1_bound, p1_bound)

        # === Initialize Bias ===
        if self.bias is not None:
            nn.init.zeros_(self.bias)

        # === Initialize Buffer ===
        # Sync the buffer with the new random parameters
        with torch.no_grad():
            self.weight.data.copy_(self.p1 * F.softplus(self.p2) + self.p3)

    def forward(self, x):
        # feature gating (x1 * x2)
        if self.training:
            # 1. Calculate effective weight with gradients enabled
            # This allows backprop to update p1 and p2
            curr_weight = self.p1 * F.softplus(self.p2) + self.p3

            # 2. Update the buffer (Like BatchNorm updating running_mean)
            # We use .detach() because the buffer is just a record, not a graph node
            self.weight.data.copy_(curr_weight.detach())

            # 3. Use the calculated weight for convolution
            w_use = curr_weight
        else:
            # Use the buffer directly.
            # This mimics BatchNorm (using running stats) and is slightly faster
            # because we skip the multiplication and ELU.
            w_use = self.weight

        return F.conv2d(
            x, w_use, self.bias,
            self.stride, self.padding, self.dilation, self.groups
        )

class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm2D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class LayerNorm1D(nn.Module):
    """LayerNorm for channels of 1D tensor(B C L)"""
    def __init__(self, num_channels, eps=1e-5, affine=True):
        super(LayerNorm1D, self).__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class ConvLayer2D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm2d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer2D, self).__init__()
        self.conv = GatedConv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x

class GatedConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=True):
        """
        1D Gated Convolution with Buffered Weight for EMA Compatibility.
        Formula: W = P3 + P1 * ELU(P2)

        Args:
            Standard nn.Conv1d arguments.
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        weight_shape = (out_channels, in_channels // groups, self.kernel_size)

        self.p3 = nn.Parameter(torch.Tensor(*weight_shape))
        self.p1 = nn.Parameter(torch.Tensor(*weight_shape))
        self.p2 = nn.Parameter(torch.Tensor(*weight_shape))

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.register_buffer('weight', torch.zeros(*weight_shape))

        self.deploy_mode = False

        self.reset_parameters()

    def reset_parameters(self):
        """Init params using Kaiming Uniform, similar to standard Conv1d"""
        nn.init.kaiming_uniform_(self.p3)
        nn.init.kaiming_uniform_(self.p1)
        nn.init.kaiming_uniform_(self.p2)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.p3)
            if fan_in != 0:
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.bias, -bound, bound)

        # Sync buffer initially
        with torch.no_grad():
            self._sync_buffer()

    def _get_effective_weight(self):
        """Compute W = P3 + P1 * ELU(P2)"""
        return self.p3 + self.p1 * F.elu(self.p2)

    def _sync_buffer(self):
        """Updates the buffer with the current effective weight value."""
        self.weight.data.copy_(self._get_effective_weight().detach())

    def forward(self, x):
        if self.deploy_mode:
            w_use = self.weight

        elif self.training:
            curr_weight = self._get_effective_weight()

            self.weight.data.copy_(curr_weight.detach())

            w_use = curr_weight

        else:
            w_use = self.weight

        return F.conv1d(
            input=x,
            weight=w_use,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )



class ConvLayer1D(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, norm=nn.BatchNorm1d, act_layer=nn.ReLU, bn_weight_init=1):
        super(ConvLayer1D, self).__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

        if self.norm:
            torch.nn.init.constant_(self.norm.weight, bn_weight_init)
            torch.nn.init.constant_(self.norm.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class FFN(nn.Module):
    def __init__(self, in_dim, dim):
        super().__init__()
        self.fc1 = ConvLayer2D(in_dim, dim, 1)
        self.fc2 = ConvLayer2D(dim, in_dim, 1, act_layer=None, bn_weight_init=0)

    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x


class Stem(nn.Module):
    def __init__(self,  in_dim=3, dim=96):
        super().__init__()
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, dim // 8, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 8, dim // 4, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 4, dim // 2, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 2, dim, kernel_size=3, stride=2, padding=1, act_layer=None))

    def forward(self, x):
        x = self.conv(x)
        return x

class PatchMerging(nn.Module):
    def __init__(self,  in_dim, out_dim, ratio=4.0):
        super().__init__()
        hidden_dim = int(out_dim * ratio)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, hidden_dim, kernel_size=1),
            ConvLayer2D(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, groups=hidden_dim),
            SqueezeExcite(hidden_dim, .25),
            ConvLayer2D(hidden_dim, out_dim, kernel_size=1, act_layer=None)
        )

        self.dwconv1 = ConvLayer2D(in_dim, in_dim, 3, padding=1, groups=in_dim, act_layer=None)
        self.dwconv2 = ConvLayer2D(out_dim, out_dim, 3, padding=1, groups=out_dim, act_layer=None)

    def forward(self, x):
        x = x + self.dwconv1(x)
        x = self.conv(x)
        x = x + self.dwconv2(x)
        return x

class HSMSSD(nn.Module):
    def __init__(self, d_model, ssd_expand=1, A_init_range=None, state_dim=64):
        super().__init__()
        # ssd_expand 控制内部维度 (d_inner)
        self.d_inner = int(ssd_expand * d_model)
        self.state_dim = state_dim
        self.d_model = d_model

        # 1. 生成 K 和 Q (替代原来的 B, C, dt)
        # 输入 d_model -> 输出 2 * state_dim (分别作为 K 和 Q)
        self.kq_proj = ConvLayer1D(d_model, 2 * state_dim, 1, norm=None, act_layer=None)

        # 2. 局部特征提取 (保留这个 DW Conv 很有必要，增强局部性)
        conv_dim = 2 * state_dim
        self.dw = ConvLayer2D(conv_dim, conv_dim, 3, 1, 1, groups=conv_dim, norm=None, act_layer=None, bn_weight_init=0)

        # 3. Gating 分支 (保持原有的 Gated 结构，类似 GLU)
        # 生成 Value 的变换和 Gate
        self.hz_proj = ConvLayer1D(d_model, 2 * self.d_inner, 1, norm=None, act_layer=None)

        # 4. 输出投影
        self.out_proj = ConvLayer1D(self.d_inner, d_model, 1, norm=None, act_layer=None, bn_weight_init=0)

        self.act = nn.SiLU()

    def forward(self, x):
        # x: [Batch, d_model, L]
        batch, _, L = x.shape
        H = int(math.sqrt(L))
        # 假设是正方形图片，如果不是请参考之前的建议传入H, W

        # === 1. 生成 Key 和 Query ===
        # 先投影，再通过 DW Conv 提取局部信息
        kq = self.kq_proj(x) # [B, 2*S, L]
        kq = self.dw(kq.view(batch, -1, H, H)).flatten(2) # [B, 2*S, L]
        k, q = torch.split(kq, [self.state_dim, self.state_dim], dim=1)

        # 对 K, Q 进行激活，保证数值稳定性 (Linear Attention 的常见做法)
        k = self.act(k)
        q = self.act(q)

        # === 2. Gating 分支 (Value) ===
        # h 是 Value 的变换, z 是 Gate
        h_v, z = torch.split(self.hz_proj(x), [self.d_inner, self.d_inner], dim=1)

        # === 3. Linear Attention 核心 (O(N) 复杂度) ===
        # 公式: Output = Q * (K^T * V)
        # 这里的 h_v 就是 V

        # Step A: 聚合全局状态 (Global Context)
        # V: [B, d_inner, L], K: [B, state_dim, L]
        # state = V @ K.T -> [B, d_inner, state_dim]
        # 这一步把长度 L 也就是空间维度消掉了，变成了紧凑的状态矩阵
        global_state = torch.matmul(h_v, k.transpose(-1, -2))

        # Step B: 分发全局信息到每个位置
        # Q: [B, state_dim, L]
        # attn_out = state @ Q -> [B, d_inner, L]
        attn_out = torch.matmul(global_state, q)

        # 归一化因子 (可选，类似 Attention 中的 1/sqrt(d))
        attn_out = attn_out * (self.state_dim ** -0.5)

        # === 4. 融合与输出 ===
        # 加上 Gating (z) 和残差连接 (这里是乘法门控)
        y = attn_out * self.act(z)

        # 最终投影
        y = self.out_proj(y)

        # 恢复空间维度 [B, C, L] -> [B, C, H, W]
        y = y.view(batch, -1, H, H).contiguous()

        return y, global_state

class EfficientViMBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4., ssd_expand=1, state_dim=64):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio

        self.mixer = HSMSSD(d_model=dim, ssd_expand=ssd_expand,state_dim=state_dim)
        self.norm = LayerNorm1D(dim)

        self.dwconv1 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0, act_layer = None)
        self.dwconv2 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, bn_weight_init=0, act_layer = None)

        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))

        #LayerScale
        self.alpha = nn.Parameter(1e-4 * torch.ones(4,dim), requires_grad=True)

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha).view(4,-1,1,1)

        # DWconv1
        x = (1-alpha[0]) * x + alpha[0] * self.dwconv1(x)

        # HSM-SSD
        x_prev = x
        x, h = self.mixer(self.norm(x.flatten(2)))
        x = (1-alpha[1]) * x_prev + alpha[1] * x

        # DWConv2
        x = (1-alpha[2]) * x + alpha[2] * self.dwconv2(x)

        # FFN
        x = (1-alpha[3]) * x + alpha[3] * self.ffn(x)
        return x, h


class EfficientViMStage(nn.Module):
    def __init__(self, in_dim, out_dim, depth,  mlp_ratio=4.,downsample=None, ssd_expand=1, state_dim=64):
        super().__init__()
        self.depth = depth
        self.blocks = nn.ModuleList([
            EfficientViMBlock(dim=in_dim, mlp_ratio=mlp_ratio, ssd_expand=ssd_expand, state_dim=state_dim) for _ in range(depth)])

        self.downsample = downsample(in_dim=in_dim, out_dim =out_dim) if downsample is not None else None

    def forward(self, x):
        for blk in self.blocks:
            x, h = blk(x)

        x_out = x
        if self.downsample is not None:
            x = self.downsample(x)
        return x, x_out, h


class Efficientgvi(nn.Module):
    def __init__(self, in_dim=3, num_classes=1000, embed_dim=[128,256,512], depths=[2, 2, 2], mlp_ratio=4., ssd_expand=1, state_dim=[49,25,9], distillation=False, **kwargs):
        super().__init__()
        self.num_layers = len(depths)
        self.num_classes = num_classes
        self.distillation =distillation
        self.patch_embed = Stem(in_dim=in_dim, dim=embed_dim[0])
        PatchMergingBlock = PatchMerging

        # build stages
        self.stages = nn.ModuleList()
        for i_layer in range(self.num_layers):
            stage = EfficientViMStage(in_dim=int(embed_dim[i_layer]),
                               out_dim=int(embed_dim[i_layer+1]) if (i_layer < self.num_layers - 1) else None,
                               depth=depths[i_layer],
                               mlp_ratio=mlp_ratio,
                               downsample=PatchMergingBlock if (i_layer < self.num_layers - 1) else None,
                               ssd_expand=ssd_expand,
                               state_dim = state_dim[i_layer])
            self.stages.append(stage)

        # Weights for multi-stage hidden-state Fusion
        #self.weights = nn.Parameter(torch.ones(4))
        self.norm = nn.ModuleList([
            LayerNorm1D(embed_dim[0]),
            LayerNorm1D(embed_dim[1]),
            LayerNorm1D(embed_dim[2]),
            LayerNorm2D(embed_dim[2]),
        ])
        self.heads = nn.ModuleList([
            nn.Linear(embed_dim[0], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[1], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity(),
            nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity()
        ])

        if distillation:
            self.weights_dist = nn.Parameter(torch.ones(4))
            self.heads_dist = nn.ModuleList([
                nn.Linear(embed_dim[0], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[1], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity(),
                nn.Linear(embed_dim[2], num_classes) if num_classes > 0 else nn.Identity()
            ])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, LayerNorm2D):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, LayerNorm1D):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.no_grad()
    def flops(self, shape=(3, 224, 224)):
        from fvcore.nn import flop_count
        supported_ops = {
            "aten::silu": None,
            "aten::neg": None,
            "aten::exp": None,
            "aten::flip": None,
            "aten::softmax": None,
            "aten::sigmoid": None,
            "aten::mul": None,
            "aten::add": None,
            "aten::mean": None,
            "aten::var": None,
            "aten::sub": None,
            "aten::sqrt": None,
            "aten::div": None,
            "aten::rsub": None,
            "aten::adaptive_avg_pool1d": None,
        }
        import copy
        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)

        del model, input

        return sum(Gflops.values()) * 1e9

    def forward(self, x):
        x = self.patch_embed(x)

        #weights = self.weights.softmax(-1)
        weights = torch.tensor([0.2, 0.4, 0.6, 0.8], device=x.device)
        z = torch.zeros((x.shape[0], self.num_classes), device=x.device)
        if self.distillation:
            weights_dist = self.weights_dist.softmax(-1)
            z_dist = torch.zeros((x.shape[0], self.num_classes), device=x.device)

        for i, stage in enumerate(self.stages):
            x, x_out, h = stage(x)

            h = self.norm[i](h)
            h = torch.nn.functional.adaptive_avg_pool1d(h, 1).flatten(1)
            z = z + weights[i] * self.heads[i](h)
            if self.distillation:
                z_dist = z_dist + weights_dist[i] * self.heads_dist[i](h)

        x = self.norm[3](x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        z = z + weights[3] * self.heads[3](x)

        if self.distillation:
            z_dist = z_dist + weights_dist[3] * self.heads_dist[3](x)
            z= z, z_dist
            if not self.training:
                z = (z[0] + z[1]) / 2

        return z


def _create_efficientgvi(variant, pretrained=False, **kwargs):
    model = build_model_with_cfg(Efficientgvi, variant, pretrained, **kwargs)
    return model


@register_model
def Efficientgvi_M1(pretrained=False, **kwargs):
    model_kwargs = dict(
        in_dim=3,
        embed_dim=[128, 192, 320],
        depths=[2, 2, 2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[64, 32, 16],
        **kwargs,
    )
    return _create_efficientgvi('efficientvim_m1', pretrained=pretrained, **model_kwargs)


@register_model
def Efficientgvi_M2(pretrained=False, **kwargs):
    model_kwargs = dict(
        in_dim=3,
        embed_dim=[128, 256, 512],
        depths=[2, 2, 2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[64, 32, 16],
        **kwargs,
    )
    return _create_efficientgvi('efficientvim_m2', pretrained=pretrained, **model_kwargs)


@register_model
def Efficientgvi_M3(pretrained=False, **kwargs):
    model_kwargs = dict(
        in_dim=3,
        embed_dim=[224, 320, 512],
        depths=[2, 2, 2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[64, 32, 16],
        **kwargs,
    )
    return _create_efficientgvi('efficientvim_m3', pretrained=pretrained, **model_kwargs)


@register_model
def Efficientgvi_M4(pretrained=False, **kwargs):
    model_kwargs = dict(
        in_dim=3,
        embed_dim=[224, 320, 512],
        depths=[3, 4, 2],
        mlp_ratio=4.,
        ssd_expand=1.,
        state_dim=[64, 32, 16],
        **kwargs,
    )
    return _create_efficientgvi('efficientvim_m4', pretrained=pretrained, **model_kwargs)
