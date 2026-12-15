"""Static INT8 (QDQ) quantization of ZipDepth ONNX with image calibration."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

SIZE = 384  # --size ile degisir


def letterbox(img, size=SIZE):
    """Resize preserving aspect ratio so both sides fit, then center-pad to size x size."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw = max(1, min(size, int(round(w * s))))
    nh = max(1, min(size, int(round(h * s))))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = r
    return canvas


def to_tensor(bgr):
    rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None]


class Reader(CalibrationDataReader):
    def __init__(self, files, input_name):
        self.input_name = input_name
        self.items = []
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            base = letterbox(img, SIZE)
            for k in range(4):
                v = base.copy()
                if k == 1:
                    v = cv2.flip(v, 1)
                elif k == 2:
                    v = np.clip(v.astype(np.int16) + 15, 0, 255).astype(np.uint8)
                elif k == 3:
                    v = np.clip(v.astype(np.int16) - 15, 0, 255).astype(np.uint8)
                self.items.append(to_tensor(v))
        self.i = 0

    def get_next(self):
        if self.i >= len(self.items):
            return None
        d = {self.input_name: self.items[self.i]}
        self.i += 1
        return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="output/zipdepth_npu_384.onnx")
    p.add_argument("--out", default="output/zipdepth_npu_384_int8_static.onnx")
    p.add_argument("--size", type=int, default=384)
    args = p.parse_args()

    global SIZE
    SIZE = args.size

    files = sorted(Path("assets/examples").glob("*.jpg")) + sorted(Path("assets/examples/imgs").glob("*.jpg")) \
        if Path("assets/examples/imgs").exists() else sorted(Path("assets/examples").glob("*.jpg"))

    m = onnx.load(args.src, load_external_data=True)
    sess = ort.InferenceSession(args.src, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    reader = Reader(files, iname)
    print(f"calibration images: {len(reader.items)}")

    quantize_static(
        args.src,
        args.out,
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )
    print("saved", args.out, Path(args.out).stat().st_size / 1e6, "MB")


if __name__ == "__main__":
    main()
