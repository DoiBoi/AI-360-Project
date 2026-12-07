"""Train every model one after another: python -m scripts.train_all"""
import subprocess
import sys

from scripts.train import MODELS

failed = []
for name in MODELS:
    print(f"\n===== {name} =====", flush=True)
    # A separate process per model, so GPU memory is freed and a crash doesn't stop the next one
    if subprocess.run([sys.executable, "-m", "scripts.train", "--model", name]).returncode != 0:
        failed.append(name)

if failed:
    sys.exit(f"Failed: {', '.join(failed)}")
