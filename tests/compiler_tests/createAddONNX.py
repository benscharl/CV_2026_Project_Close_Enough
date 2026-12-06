import onnx
from onnx import helper, TensorProto


a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 8, 2, 2])
b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 8, 2, 2])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 2, 2])

node = helper.make_node("Add", ["a", "b"], ["out"], name="add0")

graph = helper.make_graph([node], "add_only", [a, b], [out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

onnx.checker.check_model(model)
onnx.save(model, "add.onnx")