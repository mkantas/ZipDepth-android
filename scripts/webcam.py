"""
Realtime webcam depth with ZipDepth + distance estimate (cm/m).

NOTE: ZipDepth is a relative (affine-invariant) monocular depth model.
True metric depth needs calibration. This script supports MULTI-POINT calibration
and fits both linear and inverse-depth models, then picks the lower-error one.

Controls:
  - Mouse click: select measurement point
  - a: add calibration reference at current point (default 100 cm)
  - n: select next reference
  - z/x: selected ref distance -/+ 10 cm
  - c/v: selected ref distance -/+ 1 cm
  - d: delete selected reference
  - m: toggle model (auto / linear / inverse)
  - r: reset all calibration
  - q or ESC: quit

Calibration tips (for better accuracy):
  - Use at least 3-5 reference points across the range you care about (e.g. 30, 50, 100, 200, 400 cm).
  - Measure real distances from camera to object.
  - Recalibrate when scene/camera position changes.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time

import cv2
import numpy as np
import torch

from zipdepth.inference.predictor import DepthInference
from zipdepth.utils.colormap import depth_to_colormap


def fmt_dist(cm):
    if cm is None or not np.isfinite(cm):
        return "N/A"
    sign = "-" if cm < 0 else ""
    cm = abs(cm)
    if cm >= 100:
        return f"{sign}{cm/100:.2f} m"
    return f"{sign}{cm:.0f} cm"


def fit_linear(raws, cms):
    # cm = a*raw + b
    A = np.stack([raws, np.ones_like(raws)], axis=1)
    sol, *_ = np.linalg.lstsq(A, cms, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    return ("linear", a, b)


def fit_inverse(raws, cms):
    # 1/cm = p*raw + q  => cm = 1/(p*raw + q)
    y = 1.0 / np.clip(cms, 1e-3, None)
    A = np.stack([raws, np.ones_like(raws)], axis=1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    p, q = float(sol[0]), float(sol[1])
    return ("inverse", p, q)


def predict_cm(model, raw):
    if model is None:
        return None
    kind = model[0]
    if kind == "linear":
        _, a, b = model
        return a * raw + b
    if kind == "inverse":
        _, p, q = model
        denom = p * raw + q
        if abs(denom) < 1e-9:
            return None
        cm = 1.0 / denom
        if not np.isfinite(cm) or cm < 0 or cm > 100000:
            return None
        return cm
    return None


def fit_best(refs, mode="auto"):
    raws = np.array([r["raw"] for r in refs], dtype=np.float64)
    cms = np.array([r["cm"] for r in refs], dtype=np.float64)
    if len(refs) < 2:
        return None, None

    candidates = []
    if mode in ("auto", "linear"):
        try:
            candidates.append(fit_linear(raws, cms))
        except Exception:
            pass
    if mode in ("auto", "inverse"):
        try:
            candidates.append(fit_inverse(raws, cms))
        except Exception:
            pass
    if not candidates:
        return None, None

    best = None
    best_err = None
    for m in candidates:
        errs = []
        for r, c in zip(raws, cms):
            pred = predict_cm(m, float(r))
            if pred is None or not np.isfinite(pred):
                errs.append(1e9)
            else:
                errs.append(abs(pred - c))
        err = float(np.mean(errs))
        if best_err is None or err < best_err:
            best_err = err
            best = m
    return best, best_err


def draw_colorbar(panel, vmin_cm, vmax_cm, model, label="Mesafe"):
    """Draw a vertical colorbar on the right side of panel."""
    h, w = panel.shape[:2]
    bar_w = 28
    pad_right = 86
    pad_top = 40
    pad_bot = 30
    x0 = w - pad_right - bar_w
    x1 = w - pad_right
    y0 = pad_top
    y1 = h - pad_bot
    if y1 <= y0 + 10 or model is None:
        return panel

    kind = model[0]
    if kind == "linear":
        _, a, b = model
        raw_increases_means_far = a >= 0
    else:
        _, p, q = model
        raw_increases_means_far = p < 0

    if raw_increases_means_far:
        grad = np.linspace(1.0, 0.0, y1 - y0, dtype=np.float32).reshape(-1, 1)  # top=max raw=far
    else:
        grad = np.linspace(0.0, 1.0, y1 - y0, dtype=np.float32).reshape(-1, 1)  # top=min raw=far
    grad = np.repeat(grad, bar_w, axis=1)
    color = depth_to_colormap(grad)
    panel[y0:y1, x0:x1] = color
    cv2.rectangle(panel, (x0, y0), (x1, y1), (255, 255, 255), 1)

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = int(y0 + t * (y1 - y0 - 1))
        val = vmax_cm + (vmin_cm - vmax_cm) * t
        cv2.line(panel, (x1, yy), (x1 + 5, yy), (255, 255, 255), 1)
        cv2.putText(panel, fmt_dist(val), (x1 + 8, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(panel, label, (x0 - 10, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "uzak", (x0 - 2, max(12, y0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "yakin", (x0 - 2, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser(description="ZipDepth realtime webcam demo with distance estimate")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--variant", type=str, default="base", choices=["small", "base", "large", "giant"])
    parser.add_argument("--input-size", type=int, default=256, help="Model shorter-side input size (smaller=faster)")
    parser.add_argument("--ensure-multiple-of", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--npu", action="store_true", help="Use NPU-compatible upsampling (for *_npu.pth)")
    parser.add_argument("--display-width", type=int, default=640, help="Per-panel display width")
    parser.add_argument("--no-mirror", action="store_true", help="Do not mirror the webcam image")
    args = parser.parse_args()

    predictor = DepthInference(
        checkpoint_path=args.checkpoint,
        variant=args.variant,
        device=args.device,
        use_half=False,
        use_compile=False,
        input_size=args.input_size,
        ensure_multiple_of=args.ensure_multiple_of,
        warmup_iters=2,
        upsample_unfold=not args.npu,
    )

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    win_name = "ZipDepth Webcam | click sec | a=ref ekle | n=sonraki | z/x +-10cm | c/v +-1cm | d=sil | m=model | r=reset | q=cikis"
    cv2.namedWindow(win_name)

    sample_pt = {"x": None, "y": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if x >= args.display_width:
                x = x - args.display_width
            sample_pt["x"] = int(x)
            sample_pt["y"] = int(y)

    cv2.setMouseCallback(win_name, on_mouse)

    print("\nWebcam started.")
    print("Controls: click=select, a=add ref, n=next ref, z/x=-+10cm, c/v=-+1cm, d=delete ref, m=model(auto/linear/inverse), r=reset, q=quit")
    print("For better accuracy: add 3-5 refs across your range (e.g. 30,50,100,200,400 cm).")
    fps_ema = None

    refs = []  # list of {ox,oy,raw,cm}
    sel_ref = -1
    mode = "auto"  # auto|linear|inverse

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame read failed, stopping.")
                break

            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()
            with torch.no_grad():
                depth = predictor.infer_image(frame)
            t1 = time.perf_counter()

            d = depth.astype(np.float32)
            d_min, d_max = float(d.min()), float(d.max())
            if d_max - d_min > 1e-6:
                d_norm = (d - d_min) / (d_max - d_min)
            else:
                d_norm = np.zeros_like(d)

            depth_color = depth_to_colormap(d_norm)

            h, w = frame.shape[:2]
            disp_h = max(1, int(args.display_width * h / w))
            frame_disp = cv2.resize(frame, (args.display_width, disp_h), interpolation=cv2.INTER_AREA)
            depth_disp = cv2.resize(depth_color, (args.display_width, disp_h), interpolation=cv2.INTER_LINEAR)

            sx = sample_pt["x"] if sample_pt["x"] is not None else args.display_width // 2
            sy = sample_pt["y"] if sample_pt["y"] is not None else disp_h // 2
            sx = max(0, min(args.display_width - 1, sx))
            sy = max(0, min(disp_h - 1, sy))
            ox = min(w - 1, int(sx * w / args.display_width))
            oy = min(h - 1, int(sy * h / disp_h))
            raw_val = float(d[oy, ox])

            model, fit_err = fit_best(refs, mode=mode)
            est_cm = predict_cm(model, raw_val) if model is not None else None

            # colorbar range
            if model is not None:
                cm_min_raw = predict_cm(model, d_min)
                cm_max_raw = predict_cm(model, d_max)
                vals = [v for v in [cm_min_raw, cm_max_raw] if v is not None and np.isfinite(v)]
                if vals:
                    bar_lo, bar_hi = min(vals), max(vals)
                else:
                    bar_lo, bar_hi = 0.0, 100.0
            else:
                bar_lo, bar_hi = 0.0, 100.0

            # draw measurement crosshair
            for img in (frame_disp, depth_disp):
                cv2.drawMarker(img, (sx, sy), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.circle(img, (sx, sy), 5, (0, 255, 255), 1)

            # draw refs
            for i, ref in enumerate(refs):
                rx = int(ref["ox"] * args.display_width / w)
                ry = int(ref["oy"] * disp_h / h)
                color = (0, 255, 0) if i == sel_ref else (255, 128, 0)
                for img in (frame_disp, depth_disp):
                    cv2.circle(img, (rx, ry), 7, color, 2)
                    cv2.putText(img, f"R{i+1}:{fmt_dist(ref['cm'])}", (rx + 8, ry - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

            dt = t1 - t0
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema is None else (0.9 * fps_ema + 0.1 * inst_fps)

            cv2.putText(frame_disp, f"FPS {fps_ema:4.1f} ({dt*1000:4.0f}ms) in={args.input_size}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
            if est_cm is not None:
                err_txt = f" fit_err~{fit_err:.1f}cm" if fit_err is not None else ""
                cv2.putText(frame_disp, f"Mesafe: {fmt_dist(est_cm)}  [{model[0]}{err_txt} refs={len(refs)}]", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame_disp, "Mesafe: kalibrasyon gerekli (en az 2 ref, 'a' ile ekle)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.putText(frame_disp, f"raw={raw_val:.5f}  model={mode}", (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
            sel_txt = f"secili=R{sel_ref+1}({fmt_dist(refs[sel_ref]['cm'])})" if 0 <= sel_ref < len(refs) else "secili yok"
            cv2.putText(frame_disp, f"{sel_txt} | a ekle n sec z/x +-10 c/v +-1 d sil r reset", (10, disp_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 200), 1, cv2.LINE_AA)

            cv2.putText(depth_disp, "Depth map", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            if model is not None:
                depth_disp = draw_colorbar(depth_disp, bar_lo, bar_hi, model, "Mesafe")
            else:
                cv2.putText(depth_disp, "Kalibrasyon sonrasi cm/m skala", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            combined = np.hstack([frame_disp, depth_disp])
            cv2.imshow(win_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("a"):
                refs.append({"ox": ox, "oy": oy, "raw": raw_val, "cm": 100.0})
                sel_ref = len(refs) - 1
                print(f"Added R{sel_ref+1}: raw={raw_val:.5f} cm={refs[sel_ref]['cm']:.0f} (adjust with z/x/c/v)")
            elif key == ord("n"):
                if refs:
                    sel_ref = (sel_ref + 1) % len(refs)
            elif key == ord("z") and 0 <= sel_ref < len(refs):
                refs[sel_ref]["cm"] = max(1.0, refs[sel_ref]["cm"] - 10.0)
            elif key == ord("x") and 0 <= sel_ref < len(refs):
                refs[sel_ref]["cm"] = refs[sel_ref]["cm"] + 10.0
            elif key == ord("c") and 0 <= sel_ref < len(refs):
                refs[sel_ref]["cm"] = max(1.0, refs[sel_ref]["cm"] - 1.0)
            elif key == ord("v") and 0 <= sel_ref < len(refs):
                refs[sel_ref]["cm"] = refs[sel_ref]["cm"] + 1.0
            elif key == ord("d") and 0 <= sel_ref < len(refs):
                removed = refs.pop(sel_ref)
                print(f"Deleted ref (cm={removed['cm']:.0f})")
                sel_ref = min(sel_ref, len(refs) - 1)
            elif key == ord("m"):
                modes = ["auto", "linear", "inverse"]
                mode = modes[(modes.index(mode) + 1) % len(modes)]
                print(f"Model mode: {mode}")
            elif key == ord("r"):
                refs = []
                sel_ref = -1
                print("Calibration reset.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
