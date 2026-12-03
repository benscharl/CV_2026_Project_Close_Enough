import sys
import time

import numpy as np
from PIL import Image

from eval_function import (RESULTS_DIR, preprocess, preprocess_c, load_ground_truth,
                           get_image_number, get_image_paths, get_result_name,
                           PyTorchModel, OnnxModel)
# ----- Settings -----
NUM_IMAGES = 1000  # set to None to use all 50000 images
NUM_WARMUP = 5  # untimed runs before the real measurement starts
NUM_THREADS = 1

# Which images to use, given on the command line:
#   python tests/evaluate.py              -> clean images
#   python tests/evaluate.py contrast 3   -> ImageNet-C, contrast, severity 3
if len(sys.argv) == 3:
    CORRUPTION = sys.argv[1]
    SEVERITY = int(sys.argv[2])
else:
    CORRUPTION = None
    SEVERITY = None

if CORRUPTION is None:
    transform = preprocess
else:
    transform = preprocess_c

RESULTS_DIR.mkdir(exist_ok=True)

# ----- Models -----
models = {
    "pytorch": PyTorchModel(NUM_THREADS),
    "onnx": OnnxModel(NUM_THREADS),
}

# ----- Images and labels -----
image_paths = get_image_paths(CORRUPTION, SEVERITY)
if NUM_IMAGES is not None:
    image_paths = image_paths[:NUM_IMAGES]
num_images = len(image_paths)
if num_images == 0:
    sys.exit("No images found for corruption=" + str(CORRUPTION) + ", severity=" + str(SEVERITY))
print("Found", num_images, "images (corruption:", CORRUPTION, ", severity:", SEVERITY, ")")

all_labels = load_ground_truth()
labels = []
image_names = []
for path in image_paths:
    labels.append(all_labels[get_image_number(path) - 1])
    image_names.append(path.name)
labels = np.array(labels)
image_names = np.array(image_names)

# One row of logits and one time value per image, for every model
logits = {}
times = {}
for name in models:
    logits[name] = np.zeros((num_images, 1000), dtype=np.float32)
    times[name] = np.zeros(num_images)

first_input = transform(Image.open(image_paths[0]).convert("RGB")).unsqueeze(0).numpy()
for model in models.values():
    for _ in range(NUM_WARMUP):
        model.run(first_input)

for i in range(num_images):
    image = Image.open(image_paths[i]).convert("RGB")
    input_array = transform(image).unsqueeze(0).numpy()

    for name in models:
        start = time.perf_counter()
        output = models[name].run(input_array)
        end = time.perf_counter()

        logits[name][i] = output
        times[name][i] = end - start

    if (i + 1) % 100 == 0 or i + 1 == num_images:
        print("Processed", i + 1, "of", num_images, "images")

print()
for name in models:
    save_path = RESULTS_DIR / (get_result_name(name, CORRUPTION, SEVERITY) + ".npz")
    np.savez(save_path, logits=logits[name], labels=labels,
             times=times[name], image_names=image_names)

    top1 = np.mean(np.argmax(logits[name], axis=1) == labels) * 100
    mean_ms = np.mean(times[name]) * 1000
    print("-" * 30)
    print(name)
    print("\ttop-1 accuracy:", round(top1, 2), "%")
    print("\tmean time per image:", round(mean_ms, 1), "ms")