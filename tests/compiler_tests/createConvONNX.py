import numpy
import onnx
from onnx import helper, numpy_helper, TensorProto

N, C_in, H, W = 1, 3, 8, 8
C_out = 4
kH, kW = 3, 3
strides = [1, 1]
pads = [1, 1, 1, 1]
dilations = [1, 1]
group = 1

H_out = (H + pads[0] + pads[2] - dilations[0] * (kH - 1) - 1) // strides[0] + 1
W_out = (W + pads[1] + pads[3] - dilations[1] * (kW - 1) - 1) // strides[1] + 1


rng = numpy.random.default_rng(0)
w_value = rng.standard_normal((C_out, C_in // group, kH, kW)).astype(numpy.float32)
b_value = rng.standard_normal((C_out,)).astype(numpy.float32)

weight = numpy_helper.from_array(w_value, name='weight')
bias = numpy_helper.from_array(b_value, name='bias')


data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [N, C_in, H, W])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [N, C_out, H_out, W_out])

node = helper.make_node(
    "Conv",
    ["data", "weight", "bias"],
    ["out"],
    name="conv0",
    kernel_shape=[kH, kW],
    strides=strides,
    pads=pads,
    dilations=dilations,
    group=group,
)


graph = helper.make_graph([node], "conv_only", [data], [out], [weight, bias])
model = helper.make_model(graph)


onnx.checker.check_model(model)
onnx.save(model, "conv.onnx")