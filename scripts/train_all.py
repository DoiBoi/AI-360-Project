"""Train every model on both datasets, one run after another: python -m scripts.train_all"""
import subprocess
import sys

from scripts.train import MODELS

failed = []
# Mini runs go first, so problems show up before the long full-dataset runs
for dataset_flag in ("--no-full", "--full"):
    for name in MODELS:
        run = f"{name} {'full' if dataset_flag == '--full' else 'mini'}"
        print(f"\n===== {run} =====", flush=True)
        # A separate process per run, so GPU memory is freed and a crash doesn't stop the next one
        if subprocess.run([sys.executable, "-m", "scripts.train", "--model", name, dataset_flag]).returncode != 0:
            failed.append(run)

if failed:
    sys.exit(f"Failed: {', '.join(failed)}")
