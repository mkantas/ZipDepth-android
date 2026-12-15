"""Sanity check: does letterboxed input (Android path) give sane depth?

Compares 3 ways of feeding a 4:3 photo into the 192x192 model:
  A) letterbox (black bars)   <- Android uygulaması
  B) stretch (aspect bozulur)
  C) center crop
"""
import cv2
import numpy as np
import onnxruntime as ort

IMG = "assets/examples/im0.jpg"
S = 192

img = cv2.imread(IMG)
h, w = img.shape[:2]
print("image", w, "x", h)


def run(onnx, canvas):
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    x = np.transpose(rgb, (2, 0, 1))[None]
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    n = sess.get_inputs()[0].name
    return sess.run(None, {n: x})[0].reshape(S, S)


def letterbox(im, size):
    s = size / max(im.shape[:2])
    nw, nh = max(1, int(round(im.shape[1] * s))), max(1, int(round(im.shape[0] * s)))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    c = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = r
    return c, (x0, y0, nw, nh)


def crop(im, size):
    s = size / min(im.shape[:2])
    nw, nh = int(round(im.shape[1] * s)), int(round(im.shape[0] * s))
    r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (nw - size) // 2, (nh - size) // 2
    return r[y0:y0 + size, x0:x0 + size]


A, lb = letterbox(img, S)
B = cv2.resize(img, (S, S), interpolation=cv2.INTER_LINEAR)
C = crop(img, S)

for name in ("output/zd_192_single.onnx", "output/zd_192_int8.onnx"):
    a = run(name, A)
    b = run(name, B)
    c = run(name, C)
    x0, y0, nw, nh = lb
    a_in = a[y0:y0 + nh, x0:x0 + nw]
    c_in = c[(S - nh) // 2:(S - nh) // 2 + nh, (S - nw) // 2:(S - nw) // 2 + nw]
    print(f"\n{name}")
    print(f"  letterbox content {nw}x{nh}: min={a_in.min():.3f} max={a_in.max():.3f} mean={a_in.mean():.3f}")
    print(f"  crop same region      : mean={c_in.mean():.3f}")
    print(f"  corr(letterbox, crop) = {np.corrcoef(a_in.ravel(), c_in.ravel())[0,1]:.4f}")
    print(f"  corr(letterbox, stretch) = {np.corrcoef(a.ravel(), b.ravel())[0,1]:.4f}")
