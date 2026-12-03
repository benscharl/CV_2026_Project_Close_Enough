import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

from eval_function import (RESULTS_DIR, load_results, compute_metrics,
                           get_result_name, top_k_correct)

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

CORRUPTIONS = ["contrast", "defocus_blur", "gaussian_noise"]
SEVERITIES = [3, 5]

# every condition: clean images first, then each corruption and severity
conditions = [(None, None)]
for corruption in CORRUPTIONS:
    for severity in SEVERITIES:
        conditions.append((corruption, severity))

robust_top1 = {}  # robust_top1[condition][model] = top-1 accuracy in %
clean_gap = {}  # accuracy gap to the reference model on clean images
rows = []  # one row per condition and model, for the table and the CSV

for corruption, severity in conditions:
    if corruption is None:
        condition = "clean"
    else:
        condition = corruption + " " + str(severity)

    result_names = []
    for name in MODEL_ORDER:
        result_names.append(get_result_name(name, corruption, severity))
    cond_results = load_results(result_names)

    ref_name = get_result_name(REFERENCE_MODEL, corruption, severity)
    if ref_name not in cond_results:
        print("Skipping", condition, "(no results yet)")
        continue

    ref_logits = cond_results[ref_name]["logits"]
    ref_labels = cond_results[ref_name]["labels"]
    ref_pred = np.argmax(ref_logits, axis=1)
    ref_top1 = np.mean(top_k_correct(ref_logits, ref_labels, 1)) * 100

    robust_top1[condition] = {}
    for name in MODEL_ORDER:
        result_name = get_result_name(name, corruption, severity)
        if result_name not in cond_results:
            continue
        logits = cond_results[result_name]["logits"]
        labels = cond_results[result_name]["labels"]

        top1 = np.mean(top_k_correct(logits, labels, 1)) * 100
        flip_rate = np.mean(np.argmax(logits, axis=1) != ref_pred) * 100
        gap = ref_top1 - top1  # accuracy lost compared to the reference model

        if condition == "clean":
            clean_gap[name] = gap
        if name in clean_gap:
            gap_change = gap - clean_gap[name]
        else:
            gap_change = float("nan")

        robust_top1[condition][name] = top1
        rows.append([condition, name, top1, flip_rate, gap, gap_change])

# print one table
print()
print("condition".ljust(20) + "model".ljust(15) + "top1".ljust(10) + "flip_rate".ljust(12)
      + "gap".ljust(10) + "gap_change")
print("-" * 77)
for condition, name, top1, flip_rate, gap, gap_change in rows:
    print(condition.ljust(20) + name.ljust(15) + str(round(top1, 2)).ljust(10)
          + str(round(flip_rate, 2)).ljust(12) + str(round(gap, 2)).ljust(10)
          + str(round(gap_change, 2)))

with open(RESULTS_DIR / "robustness.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["condition", "model", "top1", "flip_rate", "gap", "gap_change"])
    for row in rows:
        writer.writerow(row)

# Plot 4: top-1 accuracy vs. corruption severity
if "clean" in robust_top1:
    plt.figure(figsize=(7, 4))
    for corruption in CORRUPTIONS:
        for name in MODEL_ORDER:
            if name not in robust_top1["clean"]:
                continue
            xs = [0]
            ys = [robust_top1["clean"][name]]
            for severity in SEVERITIES:
                condition = corruption + " " + str(severity)
                if condition in robust_top1 and name in robust_top1[condition]:
                    xs.append(severity)
                    ys.append(robust_top1[condition][name])
            if len(xs) > 1:
                if name == REFERENCE_MODEL:
                    style = "-"
                else:
                    style = "--"
                plt.plot(xs, ys, style, marker="o", label=corruption + " / " + name)
    plt.xticks([0] + SEVERITIES, ["clean"] + [str(s) for s in SEVERITIES])
    plt.xlabel("Corruption severity")
    plt.ylabel("Top-1 accuracy (%)")
    plt.ylim(0, 100)
    plt.title("Accuracy on corrupted images")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "robustness.png", dpi=150)
    plt.close()
print("Plots saved to", PLOTS_DIR)