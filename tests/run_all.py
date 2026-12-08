import subprocess
import sys
import time

from eval_function import TESTS, CORRUPTIONS, SEVERITIES

all_start = time.perf_counter()

# Clean images
print("=" * 30)
print("evaluating clean images")
subprocess.run([sys.executable, str(TESTS / "evaluate.py")], check=True)

# ImageNet-C conditions
for corruption in CORRUPTIONS:
    for severity in SEVERITIES:
        print("=" * 30)
        print(corruption, "severity", severity)
        subprocess.run([sys.executable, str(TESTS / "evaluate.py"),
                        corruption, str(severity)], check=True)

# Tables and plots
print("=" * 30)
print("making plots")
subprocess.run([sys.executable, str(TESTS / "plot_results.py")], check=True)

total_minutes = (time.perf_counter() - all_start) / 60
print("=" * 30)
print("total time:", round(total_minutes, 1), "min")