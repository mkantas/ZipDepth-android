import onnx
import numpy as np
import onnxruntime as ort

SRC = "output/zipdepth_npu_384_single.onnx"
OUT = "output/zd_dynamic.onnx"

m = onnx.load(SRC, load_external_data=True)

inp = m.graph.input[0]
d = inp.type.tensor_type.shape.dim
print("orig dims:", [(x.dim_value, x.dim_param) for x in d])
for i, name in ((2, "H"), (3, "W")):
    d[i].ClearField("dim_value")
    d[i].dim_param = name

o = m.graph.output[0]
od = o.type.tensor_type.shape.dim
for i, name in ((2, "Ho"), (3, "Wo")):
    od[i].ClearField("dim_value")
    od[i].dim_param = name

onnx.save(m, OUT, save_as_external_data=False)

s = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
n = s.get_inputs()[0].name
print("input:", s.get_inputs()[0].shape)
for size in (192, 256, 384):
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    y = s.run(None, {n: x})[0]
    print(size, "->", y.shape)
