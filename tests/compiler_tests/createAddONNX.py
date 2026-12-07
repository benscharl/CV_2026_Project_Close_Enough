import onnx
from onnx import helper, TensorProto


x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8, 2, 2])
out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 8, 2, 2])

node_a = helper.make_node("Relu", ["input"], ["a_out"], name="a")
node_b = helper.make_node("Relu", ["input"], ["b_out"], name="b")
node_add = helper.make_node("Add", ["a_out", "b_out"], ["output"], name="add0")

graph = helper.make_graph([node_a, node_b, node_add], "add", [x], [out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

onnx.checker.check_model(model)
onnx.save(model, "add.onnx")