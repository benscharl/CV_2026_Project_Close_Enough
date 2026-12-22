import csv
import sys
import numpy as np
import matplotlib.pyplot as plt

from eval_function import (RESULTS_DIR, load_results, compute_metrics,
                           get_result_name, top_k_correct, CORRUPTIONS, SEVERITIES,
                           COMPILED_VARIANTS, MODEL_DESCRIPTIONS)

MODEL_ORDER = ["pytorch", "onnx"] + list(COMPILED_VARIANTS)
REFERENCE_MODEL = "baseline"
SPEED_BASELINE = "baseline"

PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

results = load_results(MODEL_ORDER)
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
    writer.writerow(["model", "description"] + columns)
    for name in names:
        row = [name, MODEL_DESCRIPTIONS.get(name, "")]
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
plt.figure(figsize=(11, 4.5))
plt.bar(x - 0.2, top1_values, width=0.4, label="Top-1")
plt.bar(x + 0.2, top5_values, width=0.4, label="Top-5")
for i in range(len(names)):
    plt.text(x[i] - 0.2, top1_values[i] + 1, str(round(top1_values[i], 1)), ha="center", fontsize=7, rotation=90)
    plt.text(x[i] + 0.2, top5_values[i] + 1, str(round(top5_values[i], 1)), ha="center", fontsize=7, rotation=90)
plt.xticks(x, names, rotation=30, ha="right")
plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy per model (" + str(len(results[names[0]]["labels"])) + " clean images)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "accuracy.png", dpi=150)
plt.close()

# Plot 2: inference time per image
times_ms = []
for name in names:
    times_ms.append(results[name]["times"] * 1000)

plt.figure(figsize=(11, 4.5))
plt.boxplot(times_ms, showfliers=False, widths=0.3)
for i in range(len(names)):
    median = np.median(times_ms[i])
    plt.text(i + 1.2, median, str(round(median)) + " ms", va="center", fontsize=7)
plt.xticks(range(1, len(names) + 1), names, rotation=30, ha="right")
plt.yscale("log")
plt.ylabel("Time per image (ms, log scale)")
plt.title("Inference time per image (outliers hidden)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "inference_time.png", dpi=150)
plt.close()

# Plot 3: accuracy vs. speed trade-off
markers = ["o", "s", "D", "^", "v", "P", "X", "*", "h"]
plt.figure(figsize=(9, 5))
for i, name in enumerate(names):
    plt.scatter(metrics[name]["speedup"], metrics[name]["top1"], s=260 - 25 * i,
                marker=markers[i % len(markers)], alpha=0.8, edgecolors="black", linewidths=0.5,
                label=name + " (" + str(round(metrics[name]["speedup"], 2)) + "x, "
                + str(round(metrics[name]["top1"], 1)) + "%)")
plt.axvline(1.0, color="gray", linestyle="--", linewidth=1)
plt.xscale("log")
plt.xlabel("Speedup vs " + SPEED_BASELINE + " (median time, log scale)")
plt.ylabel("Top-1 accuracy (%)")
plt.title("Accuracy vs. speed trade-off")
plt.grid(alpha=0.3)
plt.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
plt.tight_layout()
plt.savefig(PLOTS_DIR / "tradeoff.png", dpi=150)
plt.close()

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
        times = cond_results[result_name]["times"]
        
        top1 = np.mean(top_k_correct(logits, labels, 1)) * 100
        top5 = np.mean(top_k_correct(logits, labels, 5)) * 100
        flip_rate = np.mean(np.argmax(logits, axis=1) != ref_pred) * 100
        gap = ref_top1 - top1  # accuracy lost compared to the reference model
        num_images = len(labels)
        total_time = np.sum(times)  # image loading not included
        mean_time = np.mean(times) * 1000
        median_time = np.median(times) * 1000
        
        if condition == "clean":
            clean_gap[name] = gap
        if name in clean_gap:
            gap_change = gap - clean_gap[name]
        else:
            gap_change = float("nan")

        robust_top1[condition][name] = top1
        rows.append([condition, name, num_images, round(total_time, 2), round(mean_time, 2), round(median_time, 2), round(top1, 2), round(top5, 2), round(flip_rate, 2), round(gap, 2), round(gap_change, 2)])

# print one table
print()
print("condition".ljust(20) + "model".ljust(15) + "top1".ljust(10) + "top5".ljust(10)
      + "flip_rate".ljust(12) + "gap".ljust(10) + "gap_change")
print("-" * 87)
for condition, name, num_images, total_time, mean_time, median_time, top1, top5, flip_rate, gap, gap_change in rows:
    print(condition.ljust(20) + name.ljust(15) + str(top1).ljust(10) + str(top5).ljust(10)
          + str(flip_rate).ljust(12) + str(gap).ljust(10) + str(gap_change))

with open(RESULTS_DIR / "robustness.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["condition", "model", "num_images", "total_time", "mean_time", "median_time", "top1", "top5", "flip_rate", "gap", "gap_change"])
    for row in rows:
        writer.writerow(row)

# Plot 4: top-1 accuracy vs. corruption severity
if "clean" in robust_top1:
    fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(15, 4.5), sharey=True)
    for ax, corruption in zip(axes, CORRUPTIONS):
        for i, name in enumerate(MODEL_ORDER):
            if name not in robust_top1["clean"]:
                continue
            xs = [0]
            ys = [robust_top1["clean"][name]]
            for severity in SEVERITIES:
                condition = corruption + " " + str(severity)
                if condition in robust_top1 and name in robust_top1[condition]:
                    xs.append(severity)
                    ys.append(robust_top1[condition][name])
            if name == REFERENCE_MODEL:
                style, width = "-", 2.5
            elif name in ("pytorch", "onnx"):
                style, width = ":", 1.5
            else:
                style, width = "--", 1.2
            ax.plot(xs, ys, style, linewidth=width, marker=markers[i % len(markers)],
                    markersize=9 - 0.6 * i, label=name)
        ax.set_xticks([0] + SEVERITIES)
        ax.set_xticklabels(["clean"] + [str(s) for s in SEVERITIES])
        ax.set_xlabel("Corruption severity")
        ax.set_title(corruption)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Top-1 accuracy (%)")
    axes[-1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Accuracy on corrupted images")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "robustness.png", dpi=150)
    plt.close(fig)

# Plot 5: flip rate vs. the reference model
cond_names = []
for row in rows:
    if row[0] not in cond_names:
        cond_names.append(row[0])
model_names = [name for name in MODEL_ORDER if any(row[1] == name for row in rows)]
if cond_names and model_names:
    flips = np.full((len(model_names), len(cond_names)), np.nan)
    for row in rows:
        flips[model_names.index(row[1]), cond_names.index(row[0])] = row[8]
    plt.figure(figsize=(1.3 * len(cond_names) + 3, 0.45 * len(model_names) + 1.5))
    plt.imshow(flips, cmap="Reds", aspect="auto", vmin=0, vmax=max(1.0, np.nanmax(flips)))
    for i in range(len(model_names)):
        for j in range(len(cond_names)):
            if not np.isnan(flips[i, j]):
                plt.text(j, i, str(round(flips[i, j], 2)), ha="center", va="center", fontsize=8)
    plt.xticks(range(len(cond_names)), cond_names, rotation=30, ha="right")
    plt.yticks(range(len(model_names)), model_names)
    plt.colorbar(label="Flip rate (%)")
    plt.title("Predictions that differ from " + REFERENCE_MODEL + " (%)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "flip_rate.png", dpi=150)
    plt.close()
print("Plots saved to", PLOTS_DIR)

with open(RESULTS_DIR / "models.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["model", "description"])
    for name in MODEL_ORDER:
        writer.writerow([name, MODEL_DESCRIPTIONS.get(name, "")])