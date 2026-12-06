"""
End-to-end Stage-2 evaluation: segmentation prompted by the Stage-1 YOLO box
instead of the ground-truth box (removes the "oracle box" upper bound).

For every validation polygon (553):
  gt_box     SAM+adapter prompted with the GT box            (reference, same code path)
  yolo_box   SAM+adapter prompted with the best-matching YOLO box (IoU >= 0.5, any class)
  zs_yolo    zero-shot SAM prompted with the same YOLO box
A polygon with no YOLO box at IoU >= 0.5 is a MISS: reported separately, and
counted as Dice 0 in the "end-to-end" figure.

  python eval_end_to_end.py --drive ~/SageMaker/opg-data --val_images ~/SageMaker/yolo/images/val
Writes <drive>/outputs/metrics/seg_eval_end_to_end.json
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from segment_anything import SamPredictor, sam_model_registry

_S = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("stage1", "stage2", "stage3"):
    sys.path.insert(0, os.path.join(_S, _d))
from dentex_dataset import CLASS_NAMES, load_records, poly_to_mask  # noqa: E402
from make_artifacts import iou_xyxy, load_sam  # noqa: E402


def dice(a, b):
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def summ(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "dice": round(float(v.mean()), 4) if len(v) else None,
            "std": round(float(v.std()), 4) if len(v) else None}


@torch.no_grad()
def run(a):
    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = f"{a.drive}/checkpoints"
    js = glob.glob(f"{a.drive}/data/dentex/**/*disease*.json", recursive=True)[0]
    recs = load_records(js, os.path.join(os.path.dirname(js), "xrays"))
    val = set(os.listdir(a.val_images))
    recs = [r for r in recs if r["img_file"] in val]
    by_img = defaultdict(list)
    for r in recs:
        by_img[r["img_file"]].append(r)
    print(f"val polygons {len(recs)} on {len(by_img)} images")

    yolo = YOLO(f"{ck}/yolov8_dentex.pt")
    ad = load_sam(f"{ck}/sam_vit_h_4b8939.pth", f"{ck}/adapter_best.pth", dev)
    zs = SamPredictor(sam_model_registry["vit_h"](checkpoint=f"{ck}/sam_vit_h_4b8939.pth").to(dev).eval())

    res = defaultdict(lambda: defaultdict(list))   # cond -> cls -> [dice]
    miss = defaultdict(int)
    box_iou = []
    for k, (f, rs) in enumerate(sorted(by_img.items())):
        img = cv2.imread(rs[0]["img_path"])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        det = yolo.predict(img, imgsz=1024, conf=a.conf, verbose=False)[0]
        yboxes = [b.xyxy[0].tolist() for b in det.boxes]
        ad.set_image(rgb)
        zs.set_image(rgb)
        for r in rs:
            gt = poly_to_mask(r["segmentation"], r["h"], r["w"])
            x, y, w, h = r["bbox_xywh"]
            gbox = [x, y, x + w, y + h]
            c = CLASS_NAMES[r["cls"]]
            m, _, _ = ad.predict(box=np.array(gbox), multimask_output=False)
            res["gt_box"][c].append(dice(m[0], gt))
            best, bi = 0.0, None
            for i, yb in enumerate(yboxes):
                v = iou_xyxy(yb, gbox)
                if v > best:
                    best, bi = v, i
            if bi is None or best < 0.5:
                miss[c] += 1
                res["end_to_end"][c].append(0.0)
                continue
            box_iou.append(best)
            yb = np.array(yboxes[bi])
            m, _, _ = ad.predict(box=yb, multimask_output=False)
            d = dice(m[0], gt)
            res["yolo_box"][c].append(d)
            res["end_to_end"][c].append(d)
            m, _, _ = zs.predict(box=yb, multimask_output=False)
            res["zs_yolo"][c].append(dice(m[0], gt))
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(by_img)} images")

    out = {"n_polygons": len(recs), "n_images": len(by_img), "yolo_conf": a.conf,
           "match_rule": "best YOLO box by IoU with GT box, IoU >= 0.5, class not required",
           "mean_box_iou_matched": round(float(np.mean(box_iou)), 4) if box_iou else None,
           "missed": dict(miss), "missed_total": int(sum(miss.values())),
           "conditions": {}}
    for cond, d in res.items():
        allv = [x for v in d.values() for x in v]
        out["conditions"][cond] = {"global": summ(allv),
                                   "per_class": {c: summ(v) for c, v in sorted(d.items())}}
    path = f"{a.drive}/outputs/metrics/seg_eval_end_to_end.json"
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("->", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--val_images", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    run(ap.parse_args())
