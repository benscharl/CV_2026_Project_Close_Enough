import numpy
import onnx
from onnx import helper, numpy_helper, TensorProto

shape = numpy_helper.from_array(numpy.array([1, 8], dtype=numpy.int64), name="shape")

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 1, 1])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8])

node = helper.make_node("Reshape", ["x", "shape"], ["out"], name="reshape0")
graph = helper.make_graph([node], "reshape_only", [x], [out], [shape])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

onnx.checker.check_model(model)
onnx.save(model, "reshape.onnx")