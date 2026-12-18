import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"


class TestScripts(unittest.TestCase):
    def test_model_registry(self):
        with patch.object(sys, "path", [str(TRAINING), *sys.path]):
            import timm
        names = [f"carenet_m{i}" for i in range(1, 5)]
        self.assertEqual(timm.list_models(), names)
        for name in names:
            with self.subTest(name=name):
                model = timm.create_model(name)
                self.assertEqual(model.default_cfg["architecture"], name)
                self.assertEqual(model.default_cfg["crop_pct"], 0.9)
                self.assertEqual(type(model).__name__, "CaReNet")

    def test_imagenet_commands(self):
        with patch.object(sys, "path", [str(TRAINING), *sys.path]):
            import train as trainer
        recipe = yaml.safe_load((ROOT / "configs/imagenet.yaml").read_text())
        recipes = [(f"m{i}", 224, 300) for i in range(1, 5)]
        recipes.extend([("m4", 256, 300), ("m4", 256, 450)])
        env = dict(
            os.environ,
            DRY_RUN="1",
            NPROC_PER_NODE="4",
            BATCH_SIZE="",
            CARE_ARGS="",
            OUTPUT_DIR="output",
        )
        for model, size, epochs in recipes:
            suffix = f"{model}_{size}_{epochs}ep"
            script = ROOT / "scripts" / f"train_{suffix}.sh"
            for xla in (False, True):
                with self.subTest(recipe=suffix, xla=xla):
                    cmd = ["bash", str(script)]
                    if xla:
                        cmd.append("--xla")
                    cmd.append("/data/with spaces")
                    argv = shlex.split(
                        subprocess.check_output(
                            cmd, env=env, text=True, stderr=subprocess.PIPE
                        )
                    )
                    start = argv.index(str(TRAINING / "train.py"))
                    with patch.object(sys, "argv", argv[start:]):
                        args, _ = trainer._parse_args()
                    expected = dict(
                        recipe,
                        data_dir=cmd[-1],
                        output=env["OUTPUT_DIR"],
                        experiment=f"carenet_{suffix}",
                        model=f"carenet_{model}",
                        img_size=size,
                        epochs=epochs,
                        dataset=recipe["dataset"] if xla else "",
                    )
                    self.assertDictEqual(vars(args), expected)
                    self.assertFalse(args.disable_mesa)
                    self.assertEqual(
                        (args.mixup, args.cutmix, args.mixup_switch_prob),
                        (0.8, 1.0, 0.5),
                    )
                    self.assertEqual(
                        (args.aa, args.reprob, args.smoothing),
                        ("rand-m9-mstd0.5-inc1", 0.25, 0.1),
                    )
                    self.assertEqual(
                        (args.opt_betas, args.opt_eps, args.weight_decay),
                        ([0.9, 0.999], 1e-8, 0.05),
                    )
                    self.assertEqual((args.warmup_lr, args.seed), (2e-6, 42))
                    self.assertEqual(args.data_dir, cmd[-1])
                    self.assertEqual(args.model, f"carenet_{model}")
                    self.assertEqual(args.img_size, size)
                    self.assertEqual(args.experiment, f"carenet_{suffix}")
                    self.assertEqual(
                        args.dataset, "tfds/imagenet2012:5.1.0" if xla else ""
                    )
                    self.assertEqual(args.batch_size, 512)
                    self.assertEqual(args.epochs, epochs)
                    self.assertEqual(
                        (args.opt, args.sched, args.clip_grad),
                        ("adamw", "cosine", 0.02),
                    )
                    self.assertTrue(args.model_ema)
                    self.assertEqual(args.model_ema_decay, 0.9995)
                    self.assertEqual(
                        (args.warmup_epochs, args.cooldown_epochs), (20, 10)
                    )
                    self.assertEqual((args.lr, args.min_lr), (0.0025, 0.00002))
                    optimizer = torch.optim.AdamW([torch.zeros(1)], lr=args.lr)
                    scheduler, total = trainer.create_scheduler(args, optimizer)
                    self.assertEqual(total, epochs + 10)
                    self.assertEqual(optimizer.param_groups[0]["lr"], args.warmup_lr)
                    scheduler.step(epochs)
                    self.assertEqual(optimizer.param_groups[0]["lr"], args.min_lr)
