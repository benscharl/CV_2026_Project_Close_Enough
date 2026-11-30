import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

from eval_function import RESULTS_DIR, load_results, compute_metrics

MODEL_ORDER = ["pytorch", "onnx"]
REFERENCE_MODEL = "pytorch"
SPEED_BASELINE = "pytorch"

PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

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

# Plot 1: accuracy per model
top1_values = []
top5_values = []
for name in names:
    top1_values.append(metrics[name]["top1"])
    top5_values.append(metrics[name]["top5"])

x = np.arange(len(names))
plt.figure(figsize=(7, 4))
plt.bar(x - 0.2, top1_values, width=0.4, label="Top-1")
plt.bar(x + 0.2, top5_values, width=0.4, label="Top-5")
plt.xticks(x, names)
plt.ylim(0, 100)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy per model")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "accuracy.png", dpi=150)
plt.close()

# Plot 2: inference time per image
times_ms = []
for name in names:
    times_ms.append(results[name]["times"] * 1000)

plt.figure(figsize=(7, 4))
plt.boxplot(times_ms, showfliers=False)
plt.xticks(range(1, len(names) + 1), names)
plt.ylabel("Time per image (ms)")
plt.title("Inference time per image (outliers hidden)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "inference_time.png", dpi=150)
plt.close()

# Plot 3: accuracy vs. speed trade-off
plt.figure(figsize=(6, 4))
for name in names:
    speedup = metrics[name]["speedup"]
    top1 = metrics[name]["top1"]
    plt.scatter(speedup, top1, s=60)
    plt.text(speedup, top1, "  " + name)
plt.axvline(1.0, color="gray", linestyle="--", linewidth=1)
plt.xlabel("Speedup vs " + SPEED_BASELINE + " (median time)")
plt.ylabel("Top-1 accuracy (%)")
plt.title("Accuracy vs. speed trade-off")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "tradeoff.png", dpi=150)
plt.close()

print("Plots saved to", PLOTS_DIR)