"""Reference (PyTorch, aspect-preserving 192) vs ONNX square variants A/B/C."""
import cv2
import numpy as np
import onnxruntime as ort
import torch

from zipdepth.inference.predictor import DepthInference

IMG = "assets/examples/im0.jpg"
S = 192

img = cv2.imread(IMG)
h, w = img.shape[:2]

# --- referans: kısa kenar 192, en-boy oranı korunur (eğitimdeki gibi) ---
ref_inf = DepthInference(
    "checkpoints/zipdepth_base_npu.pth", device="cpu", input_size=S, warmup_iters=1
)
ref = ref_inf.infer_image(img)
print("ref shape", ref.shape, float(ref.min()), float(ref.max()))

# referansı 0..1'e normalize et
rn = (ref - ref.min()) / (ref.max() - ref.min() + 1e-9)


def norm(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def run(onnx, canvas):
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    x = np.transpose(rgb, (2, 0, 1))[None]
    sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
    n = sess.get_inputs()[0].name
    return sess.run(None, {n: x})[0].reshape(canvas.shape[0], canvas.shape[1])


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

for onnx_path in ("output/zd_192_single.onnx", "output/zd_192_int8.onnx"):
    print("\n", onnx_path)
    a = run(onnx_path, A)
    x0, y0, nw, nh = lb
    a_content = a[y0:y0 + nh, x0:x0 + nw]
    a_full = cv2.resize(norm(a_content), (w, h), interpolation=cv2.INTER_LINEAR)
    print("  A letterbox : corr=%.4f  mean|d|=%.4f" % (
        np.corrcoef(a_full.ravel(), rn.ravel())[0, 1],
        np.mean(np.abs(a_full - rn))))

    b_full = cv2.resize(norm(run(onnx_path, B)), (w, h), interpolation=cv2.INTER_LINEAR)
    print("  B stretch   : corr=%.4f  mean|d|=%.4f" % (
        np.corrcoef(b_full.ravel(), rn.ravel())[0, 1],
        np.mean(np.abs(b_full - rn))))

    c = run(onnx_path, C)
    # crop karesi görüntünün ortasındaki 3:4 dilimi kapsar -> aynı bölgeyle karşılaştır
    cw = int(round(h * S / min(h, w) * w / w))  # placeholder
    c_full = cv2.resize(norm(c), (w, h), interpolation=cv2.INTER_LINEAR)
    print("  C crop      : corr=%.4f  mean|d|=%.4f  (farklı çerçeve)" % (
        np.corrcoef(c_full.ravel(), rn.ravel())[0, 1],
        np.mean(np.abs(c_full - rn))))
