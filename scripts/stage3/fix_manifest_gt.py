"""
Re-score an existing manifest against ALL diseases annotated on the matched tooth.

Why this exists: a tooth can carry several disease labels, and DENTEX gives each
of them the SAME whole-tooth polygon. Their IoUs against a detection therefore
tie, and make_artifacts' "best match" picked one arbitrarily -- so a prediction
of the tooth's OTHER genuine disease was scored wrong. Measured on the 10 Aug
manifest that mis-scored 3 of 135 detections (correct 74 -> 77, 54.8% -> 57.0%).

make_artifacts.py now does this at build time. This script exists so an existing
manifest can be corrected without re-running YOLO and SAM, i.e. without a GPU.

Adds two fields and rewrites `correct`:
  gt_diseases         every disease annotated on the matched tooth
  correct_single_gt   the old single-best-match verdict, kept for provenance
  correct             predicted class is among gt_diseases

Usage
  python fix_manifest_gt.py --manifest <path>/manifest.jsonl \
                            --json <path>/train_quadrant_enumeration_disease.json
"""
import argparse
import json
import os
from collections import Counter, defaultdict

CLASS_NAMES = {0: "Impacted", 1: "Caries", 2: "Periapical Lesion", 3: "Deep Caries"}


def iou_xyxy(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def run(args):
    d = json.load(open(args.json, encoding="utf-8"))
    id2file = {im["id"]: im["file_name"] for im in d["images"]}
    gt = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        gt[id2file[a["image_id"]]].append(([x, y, x + w, y + h], a["category_id_3"]))

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    changed, before, after = 0, 0, 0
    for r in rows:
        diseases = sorted({c for gb, c in gt.get(r["img_file"], [])
                           if iou_xyxy(r["bbox_xyxy"], gb) >= args.iou})
        old = bool(r.get("correct"))
        new = r["pred_cls"] in diseases
        before += old
        after += new
        if old != new:
            changed += 1
        r["gt_diseases"] = [CLASS_NAMES[c] for c in diseases]
        r.setdefault("correct_single_gt", old)
        r["correct"] = new

    n = len(rows)
    print(f"detections            : {n}")
    print(f"correct before        : {before} ({100*before/n:.1f}%)")
    print(f"correct after         : {after} ({100*after/n:.1f}%)")
    print(f"verdicts changed      : {changed}")
    print(f"teeth with >1 disease : {sum(1 for r in rows if len(r['gt_diseases']) > 1)}")
    print(f"class distribution    : {dict(Counter(r['pred_cls_name'] for r in rows))}")

    if args.dry_run:
        print("\ndry run - nothing written")
        return
    if args.backup:
        bak = args.manifest + ".bak"
        if not os.path.exists(bak):
            os.replace(args.manifest, bak)
            print(f"original kept at      : {bak}")
    with open(args.manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"rewritten             : {args.manifest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--json", required=True, help="DENTEX *disease*.json")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--backup", action="store_true", default=True)
    ap.add_argument("--dry_run", action="store_true")
    run(ap.parse_args())
