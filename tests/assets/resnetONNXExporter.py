import torch
from torchvision import models, datasets, transforms as T
from PIL import Image
import numpy as np

from torchvision.models import resnet50, ResNet50_Weights

weights = ResNet50_Weights.IMAGENET1K_V1
model = resnet50(weights=weights)
model.eval()

image_height = 224
image_width = 224
x = torch.randn(1, 3, image_height, image_width, requires_grad=True)

torch_out = model(x)
torch.onnx.export(model,                     # model being run
                  x,                            # model input (or a tuple for multiple inputs)
                  "resnet50embedded.onnx",              # where to save the model (can be a file or file-like object)
                  export_params=True,           # store the trained parameter weights inside the model file
                  do_constant_folding=True,     # whether to execute constant folding for optimization
                  input_names = ['input'],      # the model's input names
                  output_names = ['output'],    # the model's output names
                  external_data=False)




