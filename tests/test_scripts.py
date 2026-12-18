import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"


class TestScripts(unittest.TestCase):
    def test_imagenet_commands(self):
        with patch.object(sys, "path", [str(TRAINING), *sys.path]):
            import train as trainer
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
                    self.assertEqual(args.data_dir, cmd[-1])
                    self.assertEqual(args.model, "Efficientgvi_" + model.upper())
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
