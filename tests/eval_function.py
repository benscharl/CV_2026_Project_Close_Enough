from pathlib import Path
import torch
from torchvision.models import resnet50, ResNet50_Weights
import onnxruntime
from scipy.io import loadmat
from torchvision import transforms as T

TESTS = Path(__file__).resolve().parent
ASSETS = TESTS / "assets"
IMAGE_DIR = ASSETS / "ILSVRC2012_img_val_random100"
DEVKIT_DATA = ASSETS / "ILSVRC2012_devkit_t12" / "data"
RESULTS_DIR = TESTS / "results"
ONNX_MODEL = ASSETS / "resnet50.onnx"


preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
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