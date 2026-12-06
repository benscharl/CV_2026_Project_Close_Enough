import onnx
from onnx import helper, TensorProto

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 2, 2])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 2, 2])
node = helper.make_node("Relu", ["x"], ["y"], name="relu0")
graph = helper.make_graph([node], "relu_only", [x], [y])
model = helper.make_model(graph)


onnx.checker.check_model(model)
onnx.save(model, "relu.onnx")