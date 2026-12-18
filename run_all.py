"""Run the whole pipeline: validation -> descriptive -> hypotheses -> correlation -> regression."""
import subprocess
import sys
from pathlib import Path

scripts = Path(__file__).resolve().parent / "scripts"
for s in ("01_validate_data.py", "02_descriptive.py", "03_hypothesis_tests.py", "04_correlation.py", "05_regression.py"):
    print(f"\n##### {s}")
    subprocess.run([sys.executable, s], cwd=scripts, check=True)

print("\nDone. Results are in the outputs/ folder: *.csv tables, *_summary.txt, fig_*.png")
