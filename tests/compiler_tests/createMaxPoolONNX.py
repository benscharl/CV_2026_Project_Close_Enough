import onnx
from onnx import helper, TensorProto

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5, 5])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, 3, 3])

node = helper.make_node("MaxPool", ["x"], ["out"], name="maxPool0",
                        kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1],
                        ceil_mode=0)

graph = helper.make_graph([node], "maxPool_only", [x], [out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

onnx.checker.check_model(model)
onnx.save(model, "maxPool.onnx")