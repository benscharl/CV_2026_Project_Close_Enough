import numpy as np
import torch
import onnxruntime
from PIL import Image
from torchvision import transforms as T
from torchvision.models import resnet50, ResNet50_Weights
from pathlib import Path


ASSETS = Path(__file__).resolve().parent.parent / "tests/assets"
NUM_IMAGES = 100
image_paths = sorted(ASSETS.glob("ILSVRC2012_img_val_random100/ILSVRC2012_val_*.JPEG"))[:NUM_IMAGES]
with open(ASSETS / "imagenet_classes.txt", "r") as f:
    categories = [s.strip() for s in f.readlines()]


weights = ResNet50_Weights.IMAGENET1K_V1
model = resnet50(weights=weights)
model.eval()

session = onnxruntime.InferenceSession(ASSETS / "resnet50.onnx", providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name


preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def print_top5(categories, logits):
    output = logits.flatten()
    output = softmax(output)
    top5_catid = np.argsort(-output)[:5]
    for catid in top5_catid:
        print(categories[catid], output[catid])

def run_sample(session, categories, inputs):
    input_arr = inputs.cpu().detach().numpy()
    ort_outputs = session.run([], {'input':input_arr})[0]
    print_top5(categories, ort_outputs)
    return ort_outputs

num_close = 0
top1_matches = 0

for i, image_path in enumerate(image_paths):
    print("***** {} ({}/{}) *****".format(image_path.name, i + 1, len(image_paths)))

    input_image = Image.open(image_path).convert("RGB")
    input_tensor = preprocess(input_image)
    input_batch = input_tensor.unsqueeze(0)

    print("ONNX Runtime:")
    ort_output = run_sample(session, categories, input_batch)

    print("PyTroch:")
    with torch.no_grad():
        torch_output = model(input_batch)

    torch_output_np = torch_output.cpu().detach().numpy()

    print_top5(categories, torch_output_np)

    is_close = np.allclose(ort_output, torch_output_np, rtol=1e-05, atol=1e-04)
    print('PyTorch and ONNX Runtime outputs are close:', is_close)
    num_close += is_close
    top1_matches += ort_output.argmax() == torch_output_np.argmax()


print("***** Summary *****")
print("Outputs within tolerance: {}/{}".format(num_close, len(image_paths)))
print("Top-1 predictions identical: {}/{}".format(top1_matches, len(image_paths)))
