import csv
import sys
import numpy as np

from eval_function import RESULTS_DIR, load_results, compute_metrics

MODEL_ORDER = ["pytorch", "onnx"]
REFERENCE_MODEL = "pytorch"
SPEED_BASELINE = "pytorch"

results = load_results(MODEL_ORDER)
for name in results:
    print("Loaded", name, "with", len(results[name]["labels"]), "images")
    
if REFERENCE_MODEL not in results:
    sys.exit("No results for " + REFERENCE_MODEL + ". Run evaluate.py first.")

ref_names = results[REFERENCE_MODEL]["image_names"]
for name in results:
    if not np.array_equal(results[name]["image_names"], ref_names):
        sys.exit(name + " was not run on the same images as " + REFERENCE_MODEL)

names = list(results.keys())

# ----- Summary table -----
metrics = compute_metrics(results, REFERENCE_MODEL, SPEED_BASELINE)
columns = ["top1", "top5", "flip_rate", "max_logit_diff", "mean_logit_diff",
           "mean_time_ms", "median_time_ms", "speedup"]

header = "metric".ljust(18)
for name in names:
    header = header + name.ljust(15)
print(header)
print("-" * len(header))

# one row per metric
for c in columns:
    line = c.ljust(18)
    for name in names:
        value = round(metrics[name][c], 6)
        line = line + str(value).ljust(15)
    print(line)

with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model"] + columns)
    for name in names:
        row = [name]
        for c in columns:
            row.append(metrics[name][c])
        writer.writerow(row)
