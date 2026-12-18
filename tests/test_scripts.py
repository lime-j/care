import os
import shlex
import subprocess
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class TestScripts(unittest.TestCase):
    def test_imagenet_commands(self):
        recipes = [(f"m{i}", 224, 300) for i in range(1, 5)]
        recipes.extend([("m4", 256, 300), ("m4", 256, 450)])
        env = dict(
            os.environ,
            DRY_RUN="1",
            TIMM_PJRT_DIR="/tmp/fork",
            NPROC_PER_NODE="4",
            BATCH_SIZE="512",
            OUTPUT_DIR="output",
        )
        for model, size, epochs in recipes:
            suffix = f"{model}_{size}_{epochs}ep"
            script = SCRIPTS / f"train_{suffix}.sh"
            for xla in (False, True):
                with self.subTest(recipe=suffix, xla=xla):
                    cmd = ["bash", str(script)]
                    if xla:
                        cmd.append("--xla")
                    cmd.append("/data/with spaces")
                    args = shlex.split(subprocess.check_output(cmd, env=env, text=True))
                    self.assertIn(cmd[-1], args)

                    def value(flag, args=args):
                        return args[args.index(flag) + 1]

                    self.assertEqual(value("--batch-size"), "512")
                    self.assertEqual(
                        value("--model"),
                        "Efficientgvi_" + model.upper() if xla else model,
                    )
                    self.assertEqual(
                        int(value("--img-size" if xla else "--size")), size
                    )
                    self.assertEqual(
                        int(value("--epochs"))
                        + (int(value("--cooldown-epochs")) if xla else 0),
                        epochs,
                    )
                    self.assertEqual(
                        value("--experiment" if xla else "--output"),
                        f"carenet_{suffix}" if xla else f"output/carenet_{suffix}.pt",
                    )
