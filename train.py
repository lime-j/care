"""Run the bundled development trainer with its own timm import path."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    trainer = Path(__file__).resolve().parent / "training" / "train.py"
    os.execv(sys.executable, [sys.executable, str(trainer), *sys.argv[1:]])
