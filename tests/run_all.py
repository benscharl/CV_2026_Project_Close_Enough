import subprocess
import sys
import time

from eval_function import TESTS, CORRUPTIONS, SEVERITIES, COMPILED_VARIANTS

models = list(COMPILED_VARIANTS)
extra_args = []
for arg in sys.argv[1:]:
    if arg.startswith("--models="):
        models = arg.split("=", 1)[1].split(",")
    else:
        extra_args.append(arg)

# Clean images
conditions = [[]]
for corruption in CORRUPTIONS:
    for severity in SEVERITIES:
        conditions.append([corruption, str(severity)])

all_start = time.perf_counter()
failed = []
total_runs = len(models) * len(conditions)
run = 0
for model in models:
    for condition in conditions:
        run += 1
        name = " ".join(condition) if condition else "clean"
        elapsed = (time.perf_counter() - all_start) / 60
        print("=" * 30)
        print("[" + str(run) + "/" + str(total_runs) + "]", model, "|", name,
              "| elapsed", round(elapsed, 1), "min")
        result = subprocess.run([sys.executable, str(TESTS / "evaluate.py"), "--models=" + model]
                                + extra_args + condition)
        if result.returncode != 0:
            failed.append(model + " | " + name) 

# Tables and plots
print("=" * 30)
print("making plots")
subprocess.run([sys.executable, str(TESTS / "plot_results.py")], check=True)

total_minutes = (time.perf_counter() - all_start) / 60
print("=" * 30)
print("total time:", round(total_minutes, 1), "min")
if failed:
    print("FAILED runs (" + str(len(failed)) + "):")
    for f in failed:
        print("  " + f)