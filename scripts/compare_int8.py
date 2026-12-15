"""Compare FP32 vs INT8(QDQ) ZipDepth models at 192/256 on real images."""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

FILES = sorted(Path("assets/examples").glob("*.jpg"))
if not FILES:
    FILES = sorted(Path("assets/examples/imgs").glob("*.jpg"))


def letterbox(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw = max(1, min(size, int(round(w * s))))
    nh = max(1, min(size, int(round(h * s))))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[(size - nh) // 2:(size - nh) // 2 + nh, (size - nw) // 2:(size - nw) // 2 + nw] = r
    return canvas


def bench(path, x, n=8):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    for _ in range(2):
        s.run(None, {name: x})
    ts = []
    y = None
    for _ in range(n):
        t0 = time.perf_counter()
        y = s.run(None, {name: x})[0]
        ts.append((time.perf_counter() - t0) * 1000)
    return y, float(np.mean(ts)), float(np.median(ts)), s.get_inputs()[0].shape, Path(path).stat().st_size / 1e6


for size in (192, 256):
    print(f"\n=== {size} ===")
    fp32, f32m, f32med, shp, mb = bench(f"output/zd_{size}_single.onnx", None) if False else (None, 0, 0, None, 0)
    for f in FILES[:3]:
        img = cv2.imread(str(f))
        if img is None:
            continue
        lb = letterbox(img, size)
        rgb = lb[:, :, ::-1].astype(np.float32) / 255.0
        x = np.transpose(rgb, (2, 0, 1))[None]
        a, t32, med32, shp, mb32 = bench(f"output/zd_{size}_single.onnx", x)
        b, t8, med8, _, mb8 = bench(f"output/zd_{size}_int8.onnx", x)
        a = a.ravel()
        b = b.ravel()
        ar = (a - a.min()) / (a.max() - a.min() + 1e-9)
        br = (b - b.min()) / (b.max() - b.min() + 1e-9)
        print(f"{f.name[:28]:30s} shape={shp} fp32 {med32:5.1f}ms ({mb32:.1f}MB)  "
              f"int8 {med8:5.1f}ms ({mb8:.1f}MB)  mean|d|={np.mean(np.abs(ar-br)):.4f} "
              f"corr={np.corrcoef(ar, br)[0,1]:.4f}")
