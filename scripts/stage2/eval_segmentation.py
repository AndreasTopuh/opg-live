"""
Stage-2 segmentation evaluation: adapter vs zero-shot SAM, on the SAME val split.

Answers the Figure-1 "Evaluation: Dice | HD95 | per-class | ablation" box, which
so far only had Dice. Reports Dice, IoU and HD95 globally and per class.

The two runs to compare (identical split, identical box prompts):
  zero-shot : plain SAM ViT-H prompted with the lesion box  (no adapter at all)
  adapter   : SAM ViT-H + Medical SAM Adapter + trained mask decoder

Inference reuses train_adapter.run_image_encoder / decode_masks, so the numbers
are directly comparable to the training-time val Dice.

Examples
  # baseline (no adapter)
  python eval_segmentation.py --drive ~/SageMaker/opg-data \
      --sam_ckpt ~/SageMaker/opg-data/checkpoints/sam_vit_h_4b8939.pth \
      --val_images ~/SageMaker/yolo/images/val --tag zeroshot

  # trained adapter
  python eval_segmentation.py --drive ~/SageMaker/opg-data \
      --sam_ckpt ~/SageMaker/opg-data/checkpoints/sam_vit_h_4b8939.pth \
      --adapter  ~/SageMaker/opg-data/checkpoints/adapter_best.pth \
      --val_images ~/SageMaker/yolo/images/val --tag adapter
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from dentex_dataset import (
    CLASS_NAMES,
    DentexLesionDataset,
    load_records,
    stratified_split,
)
from sam_adapter import inject_adapters, load_adapter_state
from segment_anything import sam_model_registry
from train_adapter import decode_masks, run_image_encoder


def dice_iou(pred, gt):
    """pred, gt: bool HxW. Returns (dice, iou); 1.0 for two empty masks."""
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    s = pred.sum() + gt.sum()
    if s == 0:
        return 1.0, 1.0
    return 2.0 * inter / s, (inter / union if union else 1.0)


def hd95(pred, gt):
    """95th-percentile Hausdorff distance in pixels at 1024 resolution.
    NaN when either mask is empty (distance is undefined, not zero)."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    if not pred.any() or not gt.any():
        return float("nan")
    surf_p = pred ^ binary_erosion(pred)
    surf_g = gt ^ binary_erosion(gt)
    if not surf_p.any() or not surf_g.any():
        return float("nan")
    d_to_g = distance_transform_edt(~gt)[surf_p]
    d_to_p = distance_transform_edt(~pred)[surf_g]
    return float(max(np.percentile(d_to_g, 95), np.percentile(d_to_p, 95)))


@torch.no_grad()
def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    js = glob.glob(f"{args.drive}/data/dentex/**/*disease*.json", recursive=True)[0]
    xr = os.path.join(os.path.dirname(js), "xrays")
    recs = load_records(js, xr)

    val_images = None
    if args.val_images:
        val_images = [f for f in os.listdir(args.val_images)
                      if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        print(f"Reusing Stage-1 val images: {len(val_images)} files")

    tr_rec, va_rec = stratified_split(recs, val_frac=args.val_frac,
                                      group_by_image=not args.split_per_lesion,
                                      val_images=val_images)
    overlap = len({r["image_id"] for r in tr_rec} & {r["image_id"] for r in va_rec})
    print(f"Val lesions: {len(va_rec)} | val images: {len({r['image_id'] for r in va_rec})} "
          f"| OVERLAP {overlap}" + ("  <-- LEAKAGE" if overlap else "  (clean)"))

    va = DataLoader(DentexLesionDataset(va_rec), batch_size=args.bs, shuffle=False,
                    num_workers=2, collate_fn=lambda b: b)

    sam = sam_model_registry["vit_h"](checkpoint=args.sam_ckpt)
    mode = "zero-shot (plain SAM)"
    if args.adapter:
        inject_adapters(sam)
        state = torch.load(args.adapter, map_location="cpu", weights_only=False)
        load_adapter_state(sam, state["state"])
        mode = f"adapter ({os.path.basename(args.adapter)})"
        print(f"Adapter loaded (train-time Dice {state.get('dice', '?')}, "
              f"epoch {state.get('epoch', '?')})")
    sam.to(device).eval()
    print(f"Mode: {mode}\n")

    per_cls = defaultdict(lambda: {"dice": [], "iou": [], "hd95": []})
    n_empty = 0
    for bi, batch in enumerate(va):
        stacked = {"image_1024": torch.stack([b["image_1024"] for b in batch])}
        boxes = torch.stack([b["box"].view(1, 4) for b in batch])
        feats = run_image_encoder(sam, stacked, device)
        logits = decode_masks(sam, feats, boxes, device)
        probs = torch.sigmoid(logits)[:, 0].cpu().numpy() > 0.5

        for i, b in enumerate(batch):
            gt = b["gt_mask"].numpy().astype(bool)
            pr = probs[i].astype(bool)
            d, iou = dice_iou(pr, gt)
            h = hd95(pr, gt)
            if not pr.any():
                n_empty += 1
            c = int(b["cls"])
            per_cls[c]["dice"].append(d)
            per_cls[c]["iou"].append(iou)
            per_cls[c]["hd95"].append(h)
        if (bi + 1) % 25 == 0:
            print(f"  {(bi+1)*args.bs}/{len(va_rec)} lesions")

    def agg(vals):
        v = np.array([x for x in vals if not np.isnan(x)], dtype=float)
        return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))

    rows, all_d, all_i, all_h = [], [], [], []
    for c in sorted(per_cls):
        d, ds = agg(per_cls[c]["dice"])
        i, _ = agg(per_cls[c]["iou"])
        h, _ = agg(per_cls[c]["hd95"])
        n = len(per_cls[c]["dice"])
        rows.append({"class": CLASS_NAMES[c], "n": n, "dice": d, "dice_std": ds,
                     "iou": i, "hd95": h})
        all_d += per_cls[c]["dice"]
        all_i += per_cls[c]["iou"]
        all_h += per_cls[c]["hd95"]

    gd, gds = agg(all_d)
    gi, _ = agg(all_i)
    gh, _ = agg(all_h)

    print(f"\n{'class':<20}{'n':>6}{'Dice':>9}{'IoU':>9}{'HD95(px)':>11}")
    print("-" * 55)
    for r in rows:
        print(f"{r['class']:<20}{r['n']:>6}{r['dice']:>9.4f}{r['iou']:>9.4f}{r['hd95']:>11.2f}")
    print("-" * 55)
    print(f"{'GLOBAL':<20}{len(all_d):>6}{gd:>9.4f}{gi:>9.4f}{gh:>11.2f}")
    if n_empty:
        print(f"\nEmpty predicted masks: {n_empty}/{len(all_d)} (HD95 undefined, excluded)")

    out = {
        "mode": mode,
        "adapter": args.adapter or None,
        "val_lesions": len(va_rec),
        "val_images": len({r["image_id"] for r in va_rec}),
        "split": "per_lesion" if args.split_per_lesion else (
            "stage1_val_images" if val_images else "per_image"),
        "image_overlap_train_val": overlap,
        "global": {"dice": gd, "dice_std": gds, "iou": gi, "hd95": gh},
        "per_class": rows,
        "empty_predictions": n_empty,
    }
    os.makedirs(f"{args.drive}/outputs/metrics", exist_ok=True)
    path = f"{args.drive}/outputs/metrics/seg_eval_{args.tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="/content/drive/MyDrive/opg-live")
    ap.add_argument("--sam_ckpt", required=True)
    ap.add_argument("--adapter", default="", help="empty = zero-shot baseline (no adapter)")
    ap.add_argument("--val_images", default="", help="dir of Stage-1 val images")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--split_per_lesion", action="store_true", help="legacy split")
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--tag", default="run", help="suffix for the saved json")
    evaluate(ap.parse_args())
