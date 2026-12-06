import numpy
import onnx
from onnx import helper, numpy_helper, TensorProto


value = numpy.array([-1, -2], dtype=numpy.int64)
axes = numpy_helper.from_array(value, name='axes')


data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 8, 2, 2])
out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 1, 1])

node = helper.make_node("ReduceMean", ["data", "axes"], ["out"], name="reduceMean0")


graph = helper.make_graph([node], "reduceMean_only", [data], [out], [axes] )
model = helper.make_model(graph)


onnx.checker.check_model(model)
onnx.save(model, "reduceMean.onnx")