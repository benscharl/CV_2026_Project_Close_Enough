import onnx
from onnx import helper, TensorProto


data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 8, 2, 2])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 1, 1])

node = helper.make_node(
    "MaxPool",
    ["data"],
    ["out"],
    name="maxPool0",
    kernel_shape=[2, 2],
    strides=[2, 2],
    pads=[0, 0, 0, 0],
    ceil_mode=0,
)

graph = helper.make_graph([node], "maxPool_only", [data], [out])
model = helper.make_model(graph)


onnx.checker.check_model(model)
onnx.save(model, "maxPool.onnx")