"""CaReNet, adapted from the EfficientGVI development model."""

import torch
from torch import nn

from .layers import CaReConv2d

CONFIGS = {
    "m1": ((128, 192, 320), (2, 2, 2)),
    "m2": ((128, 256, 512), (2, 2, 2)),
    "m3": ((224, 320, 512), (2, 2, 2)),
    "m4": ((224, 320, 512), (3, 4, 2)),
}


class LayerNorm2D(nn.Module):
    """LayerNorm for channels of 2D tensor(B C H W)"""

    def __init__(self, num_channels, eps=1e-5, affine=True):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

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
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
            self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)  # (B, 1, H, W)
        var = x.var(dim=1, keepdim=True, unbiased=False)  # (B, 1, H, W)

        x_normalized = (x - mean) / torch.sqrt(var + self.eps)  # (B, C, H, W)

        if self.affine:
            x_normalized = x_normalized * self.weight + self.bias

        return x_normalized


class ConvLayer2D(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        norm=nn.BatchNorm2d,
        act_layer=nn.ReLU,
    ):
        super().__init__()
        self.conv = CaReConv2d(
            in_dim,
            out_dim,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class ConvLayer1D(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size=3,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        norm=nn.BatchNorm1d,
        act_layer=nn.ReLU,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.norm = norm(num_features=out_dim) if norm else None
        self.act = act_layer() if act_layer else None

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
        self.fc2 = ConvLayer2D(dim, in_dim, 1, act_layer=None)

    def forward(self, x):
        x = self.fc2(self.fc1(x))
        return x


class Stem(nn.Module):
    def __init__(self, in_dim=3, dim=96):
        super().__init__()
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, dim // 8, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 8, dim // 4, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(dim // 4, dim // 2, kernel_size=3, stride=2, padding=1),
            ConvLayer2D(
                dim // 2, dim, kernel_size=3, stride=2, padding=1, act_layer=None
            ),
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class SqueezeExcite(nn.Module):
    """SE with a 1/4 bottleneck for the CaReNet transition widths."""

    def __init__(self, channels):
        super().__init__()
        self.fc1 = nn.Conv2d(channels, channels // 4, 1)
        self.fc2 = nn.Conv2d(channels // 4, channels, 1)

    def forward(self, x):
        pooled = x.mean((2, 3), keepdim=True)
        return x * self.fc2(self.fc1(pooled).relu()).sigmoid()


class PatchMerging(nn.Module):
    def __init__(self, in_dim, out_dim, ratio=4.0):
        super().__init__()
        hidden_dim = int(out_dim * ratio)
        self.conv = nn.Sequential(
            ConvLayer2D(in_dim, hidden_dim, kernel_size=1),
            ConvLayer2D(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=hidden_dim,
            ),
            SqueezeExcite(hidden_dim),
            ConvLayer2D(hidden_dim, out_dim, kernel_size=1, act_layer=None),
        )

        self.dwconv1 = ConvLayer2D(
            in_dim, in_dim, 3, padding=1, groups=in_dim, act_layer=None
        )
        self.dwconv2 = ConvLayer2D(
            out_dim, out_dim, 3, padding=1, groups=out_dim, act_layer=None
        )

    def forward(self, x):
        x = x + self.dwconv1(x)
        x = self.conv(x)
        x = x + self.dwconv2(x)
        return x


class SimpleAttention(nn.Module):
    def __init__(self, d_model, expand=1, state_dim=64):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.state_dim = state_dim
        self.d_model = d_model

        self.kq_proj = ConvLayer1D(d_model, 2 * state_dim, 1, norm=None, act_layer=None)

        conv_dim = 2 * state_dim
        self.dw = ConvLayer2D(
            conv_dim, conv_dim, 3, 1, 1, groups=conv_dim, norm=None, act_layer=None
        )

        self.hz_proj = ConvLayer1D(
            d_model, 2 * self.d_inner, 1, norm=None, act_layer=None
        )

        self.out_proj = ConvLayer1D(self.d_inner, d_model, 1, norm=None, act_layer=None)

        self.act = nn.SiLU()

    def forward(self, x):
        batch, _, height, width = x.shape
        x = x.flatten(2)

        kq = self.kq_proj(x)  # [B, 2*S, L]
        kq = self.dw(kq.view(batch, -1, height, width)).flatten(2)  # [B, 2*S, L]
        k, q = torch.split(kq, [self.state_dim, self.state_dim], dim=1)

        k = self.act(k)
        q = self.act(q)

        h_v, z = torch.split(self.hz_proj(x), [self.d_inner, self.d_inner], dim=1)

        # Eq. 4 contracts the spatial dimension first, producing [B, D, S].
        global_state = torch.matmul(h_v, k.transpose(-1, -2))

        attn_out = torch.matmul(global_state, q)

        attn_out = attn_out * (self.state_dim**-0.5)

        y = attn_out * self.act(z)

        y = self.out_proj(y)

        y = y.view(batch, -1, height, width).contiguous()

        return y, global_state


class CaReBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, expand=1, state_dim=64):
        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio

        self.mixer = SimpleAttention(d_model=dim, expand=expand, state_dim=state_dim)
        self.norm = LayerNorm1D(dim)

        self.dwconv1 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, act_layer=None)
        self.dwconv2 = ConvLayer2D(dim, dim, 3, padding=1, groups=dim, act_layer=None)

        self.ffn = FFN(in_dim=dim, dim=int(dim * mlp_ratio))

        self.alpha = nn.Parameter(1e-4 * torch.ones(4, dim), requires_grad=True)

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha).view(4, -1, 1, 1)

        x = (1 - alpha[0]) * x + alpha[0] * self.dwconv1(x)

        x_prev = x
        x, h = self.mixer(self.norm(x.flatten(2)).reshape_as(x))
        x = (1 - alpha[1]) * x_prev + alpha[1] * x

        x = (1 - alpha[2]) * x + alpha[2] * self.dwconv2(x)

        x = (1 - alpha[3]) * x + alpha[3] * self.ffn(x)
        return x, h


class CaReStage(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        depth,
        mlp_ratio=4.0,
        downsample=None,
        expand=1,
        state_dim=64,
    ):
        super().__init__()
        self.depth = depth
        self.blocks = nn.ModuleList(
            [
                CaReBlock(
                    dim=in_dim, mlp_ratio=mlp_ratio, expand=expand, state_dim=state_dim
                )
                for _ in range(depth)
            ]
        )

        self.downsample = (
            downsample(in_dim=in_dim, out_dim=out_dim)
            if downsample is not None
            else None
        )

    def forward(self, x):
        for blk in self.blocks:
            x, h = blk(x)

        if self.downsample is not None:
            x = self.downsample(x)
        return x, h


class CaReNet(nn.Module):
    """Three stages with progressive fusion of four classification heads."""

    def __init__(self, variant="m1", num_classes=1000, in_channels=3):
        super().__init__()
        dims, depths = CONFIGS[variant]
        self.num_classes = num_classes
        self.patch_embed = Stem(in_channels, dims[0])
        self.stages = nn.ModuleList(
            CaReStage(
                dim,
                dims[i + 1] if i < 2 else None,
                depths[i],
                downsample=PatchMerging if i < 2 else None,
                state_dim=state,
            )
            for i, (dim, state) in enumerate(zip(dims, (64, 32, 16)))
        )
        self.norm = nn.ModuleList(
            [LayerNorm1D(d) for d in dims] + [LayerNorm2D(dims[-1])]
        )
        self.heads = nn.ModuleList(nn.Linear(d, num_classes) for d in (*dims, dims[-1]))
        for head in self.heads:
            nn.init.trunc_normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        x = self.patch_embed(x)
        logits = x.new_zeros((x.size(0), self.num_classes), dtype=torch.float32)
        for i, (stage, weight) in enumerate(zip(self.stages, (0.2, 0.4, 0.6))):
            x, h = stage(x)
            logits = logits + weight * self.heads[i](self.norm[i](h).mean(-1))
        return logits + 0.8 * self.heads[3](self.norm[3](x).mean((2, 3)))
