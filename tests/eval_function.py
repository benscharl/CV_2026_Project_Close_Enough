from pathlib import Path
import torch
from torchvision.models import resnet50, ResNet50_Weights
import onnxruntime
from scipy.io import loadmat
from torchvision import transforms as T
import numpy as np

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS / "assets"
IMAGE_DIR = ASSETS / "ILSVRC2012_img_val_random100"
DEVKIT_DATA = ASSETS / "ILSVRC2012_devkit_t12" / "data"
RESULTS_DIR = TESTS / "results"
ONNX_MODEL = ASSETS / "resnet50.onnx"
IMAGENET_C_DIR = ASSETS / "imagenet_c"
CORRUPTIONS = ["contrast", "defocus_blur", "gaussian_noise"]
SEVERITIES = [3, 5]


preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

preprocess_c = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_leaf_synsets():
    
    meta = loadmat(DEVKIT_DATA / "meta.mat", squeeze_me=True, struct_as_record=False)
    leaf_synsets = []
    for s in meta["synsets"]:
        if s.num_children == 0:
            leaf_synsets.append(s)
    return leaf_synsets


def get_sorted_wnids():
    # torchvision class index i belongs to the i-th WNID in sorted order
    wnids = []
    for s in load_leaf_synsets():
        wnids.append(s.WNID)
    return sorted(wnids)


def load_ground_truth():
    """
    Returns a list where entry i is the class index (0-999) of validation image number i+1.
    The devkit uses its own class IDs (1-1000), so we translate:
    devkit ID -> WNID -> torchvision index
    """
    id_to_wnid = {}
    for s in load_leaf_synsets():
        id_to_wnid[int(s.ILSVRC2012_ID)] = s.WNID

    wnid_to_index = {}
    for i, wnid in enumerate(sorted(id_to_wnid.values())):
        wnid_to_index[wnid] = i

    labels = []
    with open(DEVKIT_DATA / "ILSVRC2012_validation_ground_truth.txt", "r") as f:
        for line in f:
            wnid = id_to_wnid[int(line.strip())]
            labels.append(wnid_to_index[wnid])
    return labels


def get_image_number(image_path):
    
    return int(image_path.stem.split("_")[2])

def get_image_paths(corruption=None, severity=None):
    """
    Returns the clean images if corruption is None, otherwise the ImageNet-C
    images of that corruption and severity. Sorted by image number, so clean
    and corrupted runs use the same images in the same order.
    """
    if corruption is None:
        paths = list(IMAGE_DIR.glob("ILSVRC2012_val_*.JPEG"))
    else:
        folder = IMAGENET_C_DIR / corruption / str(severity)
        paths = list(folder.glob("*/ILSVRC2012_val_*.JPEG"))
    return sorted(paths, key=get_image_number)


def get_result_name(model_name, corruption=None, severity=None):
    # "pytorch" for clean images, "pytorch_contrast_3" for ImageNet-C
    if corruption is None:
        return model_name
    return model_name + "_" + corruption + "_" + str(severity)

#--------Model classes for evaluate.py --------

# Every model class has the same method, so evaluate.py can treat all models the same way. To add a new model, add a new class.

class PyTorchModel:
    def __init__(self, num_threads=1):
        torch.set_num_threads(num_threads)
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.model.eval()

    def run(self, input_array):
        """Input: 1x3x224x224 float32 array. Output: logits with shape (1000,)."""
        with torch.no_grad():
            output = self.model(torch.from_numpy(input_array))
        return output.numpy()[0]

class OnnxModel:
    def __init__(self, num_threads=1):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = num_threads
        self.session = onnxruntime.InferenceSession(str(ONNX_MODEL), options, providers=["CPUExecutionProvider"])

    def run(self, input_array):
        output = self.session.run(None, {"input": input_array})[0]
        return output[0]

#--------For visualization --------
def load_results(model_names):
    results = {}
    for name in model_names:
        path = RESULTS_DIR / (name + ".npz")
        if not path.exists():
            continue
        with np.load(path) as data:
            results[name] = {
                "logits": data["logits"],
                "labels": data["labels"],
                "times": data["times"],
                "image_names": data["image_names"],
            }
    return results


def top_k_correct(logits, labels, k):
    """Returns a boolean array: True if the label is in the top-k predictions of that image."""
    top_k = np.argsort(-logits, axis=1)[:, :k]  # indices of the k largest logits per image
    correct = np.zeros(len(labels), dtype=bool)
    for i in range(len(labels)):
        correct[i] = labels[i] in top_k[i]
    return correct


def compute_metrics(results, reference_model, speed_baseline):
    ref_logits = results[reference_model]["logits"]
    ref_pred = np.argmax(ref_logits, axis=1)
    baseline_time = np.median(results[speed_baseline]["times"])

    metrics = {}
    for name in results:
        logits = results[name]["logits"]
        labels = results[name]["labels"]
        times = results[name]["times"]

        # accuracy against the ground truth
        top1 = np.mean(top_k_correct(logits, labels, 1)) * 100
        top5 = np.mean(top_k_correct(logits, labels, 5)) * 100

        # how different the outputs are from the reference model
        pred = np.argmax(logits, axis=1)
        flip_rate = np.mean(pred != ref_pred) * 100
        diff = np.abs(logits - ref_logits)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)

        # speed
        mean_time_ms = np.mean(times) * 1000
        median_time_ms = np.median(times) * 1000
        speedup = baseline_time / np.median(times)

        metrics[name] = {
            "top1": top1,
            "top5": top5,
            "flip_rate": flip_rate,
            "max_logit_diff": max_diff,
            "mean_logit_diff": mean_diff,
            "mean_time_ms": mean_time_ms,
            "median_time_ms": median_time_ms,
            "speedup": speedup,
        }
    return metrics