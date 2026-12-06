"""
Figure 5.x: qualitative Stage-2 examples -- one validation polygon per class,
columns = image crop | ground truth | SAM zero-shot | SAM + adapter.
Uses the same ground-truth box prompt for both models. Per-panel Dice printed.

  python make_qualitative.py --drive ~/SageMaker/opg-data \
      --val_images ~/SageMaker/yolo/images/val
Writes <drive>/outputs/figures/Fig5_x_qualitative_masks.png (+ .json with the picks)
"""
import argparse
import glob
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402

_S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("stage1", "stage2", "stage3"):
    sys.path.insert(0, os.path.join(_S, _d))
from dentex_dataset import CLASS_NAMES, load_records, poly_to_mask  # noqa: E402
from make_artifacts import load_sam  # noqa: E402


def dice(a, b):
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s


def overlay(img, mask, color):
    out = img.copy()
    c = np.zeros_like(img)
    c[mask > 0] = color
    return cv2.addWeighted(c, 0.45, out, 1.0, 0)


def run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = f"{a.drive}/checkpoints"
    js = glob.glob(f"{a.drive}/data/dentex/**/*disease*.json", recursive=True)[0]
    recs = load_records(js, os.path.join(os.path.dirname(js), "xrays"))
    val = set(os.listdir(a.val_images))
    recs = [r for r in recs if r["img_file"] in val]

    zs = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{ck}/sam_vit_h_4b8939.pth").to(dev).eval())
    ad = load_sam(f"{ck}/sam_vit_h_4b8939.pth", f"{ck}/adapter_best.pth", dev)

    rng = np.random.default_rng(a.seed)
    picks = []
    for c in sorted(CLASS_NAMES):
        cand = [r for r in recs if r["cls"] == c]
        picks.append(cand[int(rng.integers(len(cand)))])   # random, not cherry-picked

    fig, axes = plt.subplots(len(picks), 4, figsize=(7.2, 2.0 * len(picks)))
    meta = []
    for row, r in zip(axes, picks):
        img = cv2.imread(r["img_path"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt = poly_to_mask(r["segmentation"], r["h"], r["w"])
        x, y, w, h = r["bbox_xywh"]
        box = np.array([x, y, x + w, y + h])
        masks = {}
        for name, p in (("zs", zs), ("ad", ad)):
            p.set_image(rgb)
            with torch.no_grad():
                m, _, _ = p.predict(box=box, multimask_output=False)
            masks[name] = m[0].astype(np.uint8)
        pad = int(0.25 * max(w, h))
        x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
        x1, y1 = min(r["w"], int(x + w) + pad), min(r["h"], int(y + h) + pad)
        crop = lambda im: im[y0:y1, x0:x1]
        d_zs, d_ad = dice(masks["zs"], gt), dice(masks["ad"], gt)
        panels = [(crop(rgb), CLASS_NAMES[r["cls"]]),
                  (crop(overlay(rgb, gt, (27, 175, 122))), "Ground truth"),
                  (crop(overlay(rgb, masks["zs"], (235, 104, 52))), f"Zero-shot  Dice {d_zs:.3f}"),
                  (crop(overlay(rgb, masks["ad"], (42, 120, 214))), f"Adapter  Dice {d_ad:.3f}")]
        for ax, (im, t) in zip(row, panels):
            ax.imshow(im); ax.set_title(t, fontsize=8); ax.axis("off")
        meta.append({"ann_id": r["ann_id"], "img_file": r["img_file"], "class": CLASS_NAMES[r["cls"]],
                     "dice_zeroshot": round(float(d_zs), 4), "dice_adapter": round(float(d_ad), 4)})
    fig.tight_layout()
    out_dir = f"{a.drive}/outputs/figures"
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f"{out_dir}/Fig5_x_qualitative_masks.png", dpi=300, bbox_inches="tight")
    json.dump(meta, open(f"{out_dir}/Fig5_x_qualitative_masks.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--val_images", required=True)
    ap.add_argument("--seed", type=int, default=42)
    run(ap.parse_args())
