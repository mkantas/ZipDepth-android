"""Convert ZipDepth ONNX to FP16 / INT8, verify with ONNX Runtime, report size & latency."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic


def bench(path, runs=10):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.rand(1, 3, 384, 384).astype(np.float32)
    if inp.type == "tensor(float16)":
        x = x.astype(np.float16)
    for _ in range(3):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        y = sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts), y[0], inp.name, inp.type


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="output/zipdepth_npu_384.onnx")
    p.add_argument("--outdir", default="output")
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()

    src = Path(args.src)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # load external data (fp32 graph is split into .data file)
    m = onnx.load(str(src), load_external_data=True)
    print(f"src: {src} ({src.stat().st_size/1e6:.1f} MB graph)")

    # --- FP32 baseline timing
    ts, y32, iname, itype = bench(str(src), args.runs)
    print(f"FP32  : size={sum(f.stat().st_size for f in src.parent.glob(src.stem + '*'))/1e6:6.1f} MB  "
          f"latency={ts.mean():6.1f} ms (median {np.median(ts):6.1f})  input={itype}")

    # --- FP16
    fp16_path = outdir / "zipdepth_npu_384_fp16.onnx"
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, str(fp16_path))
    ts, y16, iname, itype = bench(str(fp16_path), args.runs)
    print(f"FP16  : size={fp16_path.stat().st_size/1e6:6.1f} MB  "
          f"latency={ts.mean():6.1f} ms (median {np.median(ts):6.1f})  input={itype}")
    d = np.abs(y16.astype(np.float32) - y32.astype(np.float32))
    print(f"        fp16 vs fp32: max_abs_diff={d.max():.5f}  mean_abs_diff={d.mean():.6f}")

    # --- INT8 (dynamic)
    i8_path = outdir / "zipdepth_npu_384_int8.onnx"
    quantize_dynamic(str(src), str(i8_path), weight_type=QuantType.QInt8)
    ts, y8, iname, itype = bench(str(i8_path), args.runs)
    print(f"INT8  : size={i8_path.stat().st_size/1e6:6.1f} MB  "
          f"latency={ts.mean():6.1f} ms (median {np.median(ts):6.1f})  input={itype}")
    d = np.abs(y8.astype(np.float32) - y32.astype(np.float32))
    print(f"        int8 vs fp32: max_abs_diff={d.max():.5f}  mean_abs_diff={d.mean():.6f}")


if __name__ == "__main__":
    main()
