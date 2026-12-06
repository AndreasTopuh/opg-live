"""
RQ3: per-stage inference latency of the full pipeline on ONE GPU.

Times, per validation radiograph (CUDA-synchronised, after warm-up):
  stage1_disease_ms   YOLOv8m disease detector
  stage1_enum_ms      YOLOv8m tooth enumeration
  stage2_encode_ms    SAM ViT-H (+adapter) image encoder (SamPredictor.set_image)
  stage2_decode_ms    mask decoder, per detection (box prompt)
  total_ms            stage1 + stage1b + encode + all decodes for that image

  python measure_latency.py --drive ~/SageMaker/opg-data \
      --images_dir ~/SageMaker/yolo/images/val --n 30
Writes <drive>/outputs/metrics/latency_<gpu>.json
"""
import argparse
import glob
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import torch

_S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # scripts/
for _d in ("stage1", "stage2", "stage3"):
    sys.path.insert(0, os.path.join(_S, _d))
from make_artifacts import load_sam  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def tick():
    sync()
    return time.perf_counter()


def stats(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "mean": round(float(v.mean()), 1), "median": round(float(np.median(v)), 1),
            "p95": round(float(np.percentile(v, 95)), 1), "min": round(float(v.min()), 1),
            "max": round(float(v.max()), 1)}


def run(a):
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = f"{a.drive}/checkpoints"
    disease = YOLO(f"{ck}/yolov8_dentex.pt")
    enum = YOLO(f"{ck}/yolov8_enum.pt")
    pred = load_sam(f"{ck}/sam_vit_h_4b8939.pth", f"{ck}/adapter_best.pth", dev)

    imgs = sorted(glob.glob(os.path.join(a.images_dir, "*.png")) +
                  glob.glob(os.path.join(a.images_dir, "*.jpg")))
    imgs = imgs[: a.warmup + a.n]
    print(f"{len(imgs)} images ({a.warmup} warm-up) on {dev}")

    rec = {"disease": [], "enum": [], "encode": [], "decode": [], "total": [], "n_det": []}
    for i, p in enumerate(imgs):
        img = cv2.imread(p)
        t0 = tick()
        r = disease.predict(img, imgsz=1024, conf=a.conf, verbose=False)[0]
        t1 = tick()
        enum.predict(img, imgsz=1024, conf=a.conf, verbose=False)
        t2 = tick()
        pred.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        t3 = tick()
        dec = []
        with torch.no_grad():
            for b in r.boxes:
                s = tick()
                pred.predict(box=np.array(b.xyxy[0].tolist()), multimask_output=False)
                dec.append((tick() - s) * 1000)
        t4 = tick()
        if i < a.warmup:
            continue
        rec["disease"].append((t1 - t0) * 1000)
        rec["enum"].append((t2 - t1) * 1000)
        rec["encode"].append((t3 - t2) * 1000)
        rec["decode"] += dec
        rec["total"].append((t4 - t0) * 1000)
        rec["n_det"].append(len(dec))

    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor()
    out = {
        "gpu": gpu, "torch": torch.__version__, "imgsz": 1024, "conf": a.conf,
        "n_images": len(rec["total"]), "warmup": a.warmup,
        "stage1_disease_ms": stats(rec["disease"]),
        "stage1_enum_ms": stats(rec["enum"]),
        "stage2_encode_ms": stats(rec["encode"]),
        "stage2_decode_ms_per_detection": stats(rec["decode"]) if rec["decode"] else None,
        "detections_per_image": stats(rec["n_det"]),
        "total_stage1_2_ms_per_image": stats(rec["total"]),
        "note": "CUDA-synchronised wall time; image read from disk excluded; Stage 3 (API) timed separately.",
    }
    tag = gpu.replace("NVIDIA ", "").replace(" ", "_")
    path = f"{a.drive}/outputs/metrics/latency_{tag}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--conf", type=float, default=0.25)
    run(ap.parse_args())
