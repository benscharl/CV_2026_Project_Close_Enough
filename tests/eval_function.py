from pathlib import Path
import torch
from torchvision.models import resnet50, ResNet50_Weights
import onnxruntime
from scipy.io import loadmat
from torchvision import transforms as T
import numpy as np
import ctypes
import llvmlite.binding as llvm

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS / "assets"
IMAGE_DIR = ASSETS / "ILSVRC2012_img_val_random100"
DEVKIT_DATA = ASSETS / "ILSVRC2012_devkit_t12" / "data"
RESULTS_DIR = TESTS / "results"
ONNX_MODEL = ASSETS / "resnet50embedded.onnx"
IMAGENET_C_DIR = ASSETS / "imagenet_c"
CORRUPTIONS = ["contrast", "defocus_blur", "gaussian_noise"]
SEVERITIES = [3, 5]
COMPILED_DIR = TESTS.parent / "compiler" / "build" / "local"
COMPILED_FUNCTION = "resnet50embedded"
COMPILED_VARIANTS = {
    "baseline":              "resnet_baseline.ll",
    "reassoc":               "resnet_reassoc.ll",
    "contract":              "resnet_contract.ll",
    "fuse":                  "resnet_fuse.ll",
    "reassoc_fuse":          "resnet_reassoc_fuse.ll",
    "contract_fuse":         "resnet_contract_fuse.ll",
    "reassoc_contract_fuse": "resnet_reassoc_contract_fuse.ll",
}
MODEL_DESCRIPTIONS = {
    "pytorch":               "Reference: PyTorch (CPU)",
    "onnx":                  "Reference: ONNX Runtime (CPU)",
    "baseline":              "Our compiler, no approximation (strict IEEE float order)",
    "reassoc":               "Approximation: float ops may be reordered (LLVM reassoc flag)",
    "contract":              "Approximation: a*b+c may become one FMA (LLVM contract flag)",
    "fuse":                  "Optimization (exact): Conv+Add+Relu fused into one loop",
    "reassoc_fuse":          "reassoc + fuse",
    "contract_fuse":         "contract + fuse",
    "reassoc_contract_fuse": "reassoc + contract + fuse",
}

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

def create_execution_engine():
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()

    target = llvm.Target.from_default_triple()
    
    target_machine = target.create_target_machine(
        cpu=llvm.get_host_cpu_name(),
        features=llvm.get_host_cpu_features().flatten(),
        codemodel="large")
    
    backing_mod = llvm.parse_assembly("")
    engine = llvm.create_mcjit_compiler(backing_mod, target_machine)
    return engine, target_machine


def optimize_module(mod, target_machine, speed_level=2):
    pto = llvm.create_pipeline_tuning_options(speed_level=speed_level)
    pass_builder = llvm.create_pass_builder(target_machine, pto)
    pass_builder.getModulePassManager().run(mod, pass_builder)


def compile_ir(engine, target_machine, llvm_ir):
    mod = llvm.parse_assembly(llvm_ir)
    mod.verify()
    optimize_module(mod, target_machine)
    engine.add_module(mod)
    engine.finalize_object()
    return mod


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

class CompiledModel:
    """
    ResNet-50 compiled by our own compiler, loaded from a .ll file
    """

    def __init__(self, ll_path, function_name=COMPILED_FUNCTION):
        with open(ll_path, "r") as f:
            llvm_ir = f.read()

        self.engine, target_machine = create_execution_engine()
        self.mod = compile_ir(self.engine, target_machine, llvm_ir)

        func_ptr = self.engine.get_function_address(function_name)
        if func_ptr == 0:
            raise ValueError(function_name + " not found in " + str(ll_path))

        self.float_ptr = ctypes.POINTER(ctypes.c_float)
        self.cfunc = ctypes.CFUNCTYPE(None, self.float_ptr, ctypes.c_void_p, self.float_ptr)(func_ptr)

    def run(self, input_array):
        """Input: 1x3x224x224 float32 array. Output: logits with shape (1000,)."""
        data = np.ascontiguousarray(input_array, dtype=np.float32)
        output = np.empty(1000, dtype=np.float32)
        self.cfunc(data.ctypes.data_as(self.float_ptr), None, output.ctypes.data_as(self.float_ptr))
        return output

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
    if results:
        n = min(len(r["labels"]) for r in results.values())
        for r in results.values():
            for key in r:
                r[key] = r[key][:n]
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