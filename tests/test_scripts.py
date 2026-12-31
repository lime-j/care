import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"


class TestScripts(unittest.TestCase):
    def test_m1_learning_rate_overrides(self):
        script = ROOT / "scripts/train_m1_224_300ep.sh"
        env = dict(os.environ, DRY_RUN="1", CARE_ARGS="")
        cmd = ["bash", str(script), "/data"]
        argv = shlex.split(
            subprocess.check_output(cmd + ["--lr", "0.001"], env=env, text=True)
        )
        self.assertEqual(argv[-2:], ["--lr", "0.001"])
        env["CARE_ARGS"] = "previous run/args.yaml"
        argv = shlex.split(subprocess.check_output(cmd, env=env, text=True))
        self.assertNotIn("--lr", argv)
        self.assertEqual(argv[argv.index("--config") + 1], env["CARE_ARGS"])

    def test_m1_gpu_recipe(self):
        # Record the three trainer invocations without allocating a GPU.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "new run"
            for name in (
                "train.bin",
                "train_offsets.npy",
                "train_labels.npy",
                "val_224.raw",
                "val_labels.npy",
            ):
                (root / name).write_bytes(b"x")
            recorder = root / "record"
            recorder.write_text(
                """#!/usr/bin/env bash
set -eu
printf '%s ' "$DALI_HHT" >> "$OUTPUT_DIR/commands"
printf '%q ' "$@" >> "$OUTPUT_DIR/commands"
echo >> "$OUTPUT_DIR/commands"
while [[ $1 != --max-epochs ]]; do shift; done
echo "$(($2 - 1)),ok" >> "$OUTPUT_DIR/summary.csv"
echo ok > "$OUTPUT_DIR/last.pth.tar"
echo ok > "$OUTPUT_DIR/args.yaml"
"""
            )
            recorder.chmod(0o755)
            cmd = ["bash", str(ROOT / "scripts/train_m1_224_300ep_fast.sh")]
            env = dict(os.environ, DATA=tmp, OUTPUT_DIR=str(out), PYTHON=str(recorder))
            subprocess.run(cmd, check=True, env=env)
            lines = (out / "commands").read_text().splitlines()
            self.assertEqual(len(lines), 3)
            for line, cap, workers, hht in zip(
                lines, (3, 5, 300), (10, 14, 16), (250000, 0, 250000)
            ):
                argv = shlex.split(line)
                self.assertEqual(int(argv[0]), hht)
                expected = {
                    "--max-epochs": cap,
                    "--workers": workers,
                    "--epochs": 300,
                    "--batch-size": 2048,
                    "--grad-accum": 1,
                    "--lr": 0.00275,
                    "--bn-group-size": 512,
                    "--mixup-group-size": 512,
                    "--steps-per-epoch": 632,
                    "--ema-decay": 0.9995,
                }
                for flag, value in expected.items():
                    self.assertEqual(argv[argv.index(flag) + 1], str(value))
                self.assertEqual("--resume" in argv, cap > 3)
                if cap > 3:
                    self.assertEqual(
                        argv[argv.index("--resume") + 1], str(out / "last.pth.tar")
                    )
            # A second run must leave the existing checkpoints intact.
            second = subprocess.run(cmd, env=env, capture_output=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual((out / "commands").read_text().splitlines(), lines)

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
                        lr=0.00275 if model == "m1" else 0.0025,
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
                    self.assertEqual(args.min_lr, 0.00002)
                    optimizer = torch.optim.AdamW([torch.zeros(1)], lr=args.lr)
                    scheduler, total = trainer.create_scheduler(args, optimizer)
                    self.assertEqual(total, epochs + 10)
                    self.assertEqual(optimizer.param_groups[0]["lr"], args.warmup_lr)
                    scheduler.step(epochs)
                    self.assertEqual(optimizer.param_groups[0]["lr"], args.min_lr)
