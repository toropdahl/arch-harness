#!/usr/bin/env python3
"""Run one experiment config: python scripts/run.py configs/<file>.yaml"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.config import load_config
from harness.runner import run

if __name__ == "__main__":
    run(load_config(sys.argv[1]))
