#!/usr/bin/env python3
"""Run all 18 experiments: python run_all_models.py.

Useful options:
    python run_all_models.py --list-experiments
    python run_all_models.py --resume
    python run_all_models.py --output-dir /your/output/folder
"""

from germline_ablation.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
