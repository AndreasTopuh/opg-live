"""Tables and intervals for the official test set.  python analyze_test.py [stage1ci]  -> results/summary.json"""
import json, os, sys
import numpy as np
CODE = os.path.dirname(os.path.abspath(__file__)); HERE = os.environ.get("TESTSET_RUN") or CODE      # HERE = run folder with data/ and results/
NAMES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]; B = 10000
OLD = f"{HERE}/../FINAL_PAPER_THESIS/04_Hasil_dan_Angka"


def stage1ci():
    """Per-radiograph statistics of the Ultralytics validator, then mAP over resampled radiographs (1,000 draws: each needs a full AP run)."""
    os.environ["YOLO_CONFIG_DIR"] = f"{HERE}/results/ultralytics_config"; sys.path[:0] = [CODE, f"{HERE}/ultralytics_8.4.72"]
    import x86_resize; x86_resize.install()
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import ap_per_class
    keep = {}

    class V(DetectionValidator):
        def get_stats(self):
            keep.update({k: [np.asarray(x) for x in v] for k, v in self.metrics.stats.items()}); return super().get_stats()
    out = {}
    for tag, kw in (("four classes", {}), ("class ignored", {"single_cls": True})):
        keep.clear(); r = YOLO(f"{CODE}/../../../checkpoints/yolov8_dentex.pt").val(validator=V, data=f"{HERE}/yolo/dentex_test.yaml", imgsz=1024, device="cpu", workers=0, plots=False, verbose=False, project=f"{HERE}/results/yolo", name="ci", exist_ok=True)if not kw else \
            YOLO(f"{CODE}/../../../checkpoints/yolov8_dentex.pt").val(validator=V, data=f"{HERE}/yolo/dentex_test.yaml", imgsz=1024, device="cpu", workers=0, plots=False, verbose=False, project=f"{HERE}/results/yolo", name="ci", exist_ok=True, **kw)
        n = len(keep["tp"]); rng = np.random.default_rng(42); bs = []
        ap = lambda I: ap_per_class(*(np.concatenate([keep[k][i] for i in I], 0) for k in ("tp", "conf", "pred_cls", "target_cls")))[5]
        full = ap(range(n)); assert abs(full.mean() - float(r.box.map)) < 1e-6
        for _ in range(1000): a = ap(rng.integers(0, n, n)); bs.append((a[:, 0].mean(), a.mean()))
        lo, hi = np.percentile(np.array(bs), [2.5, 97.5], 0); out[tag] = {"images": n, "map50": float(full[:, 0].mean()), "map50_ci": [lo[0], hi[0]], "map": float(full.mean()), "map_ci": [lo[1], hi[1]]}
    json.dump(out, open(f"{HERE}/results/stage1_ci.json", "w"), indent=1); print(json.dumps(out, indent=1))


def main():
    R = [json.loads(l) for l in open(f"{HERE}/results/stage2.jsonl")]; imgs = sorted({r["img"] for r in R}); ix = {f: i for i, f in enumerate(imgs)}
    g = np.array([ix[r["img"]] for r in R]); c = np.array([r["cls"] for r in R]); hit = np.array(["yolo" in r for r in R])
    col = {f"{m}_{k}": np.array([r[m][k] for r in R], float) for m in ("zs", "ad") for k in ("dice", "iou", "hd95")}; col["ad_gt_full"] = np.array([r["ad"]["dice_full"] for r in R])
    col["gain"] = col["ad_dice"] - col["zs_dice"]; col["found"] = hit.astype(float)
    for m in ("ad", "zs"): col[f"{m}_yolo"] = np.array([r["yolo"][m] if h else np.nan for r, h in zip(R, hit)])
    col["gain_yolo"] = col["ad_yolo"] - col["zs_yolo"]; col["end_to_end"] = np.where(hit, col["ad_yolo"], 0.0)
    rng = np.random.default_rng(42); W = np.stack([np.bincount(rng.integers(0, len(imgs), len(imgs)), minlength=len(imgs)) for _ in range(B)]).astype(np.float32)

    def stat(v, mask):
        ok = mask & ~np.isnan(v); s = np.bincount(g[ok], v[ok], len(imgs)); n = np.bincount(g[ok], minlength=len(imgs)); b = (W @ s) / np.maximum(W @ n, 1e-9)
        return {"n": int(ok.sum()), "mean": float(v[ok].mean()), "sd": float(v[ok].std()), "ci": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
    S = {"radiographs_with_a_finding": len(imgs), "polygons": len(R), "empty_masks": {m: int(np.isnan(col[f"{m}_hd95"]).sum()) for m in ("zs", "ad")}}
    for name, mask in [("All", np.ones(len(R), bool))] + [(n, c == i) for i, n in enumerate(NAMES)]: S[name] = {k: stat(v, mask) for k, v in col.items()}
    S["All"]["polygons_adapter_better"] = float((col["gain"] > 0).mean()); S["mean_box_iou"] = float(np.mean([r["yolo"]["iou"] for r in R if "yolo" in r]))
    S["class_right_when_found"] = float(np.mean([r["yolo"]["cls"] == r["cls"] for r in R if "yolo" in r]))
    json.dump(S, open(f"{HERE}/results/summary.json", "w"), indent=1)
    va, vz, ve = (json.load(open(f"{OLD}/{f}")) for f in ("seg_eval_adapter.json", "seg_eval_zeroshot.json", "seg_eval_end_to_end.json"))
    val = {"zs_dice": vz["global"]["dice"], "ad_dice": va["global"]["dice"], "zs_iou": vz["global"]["iou"], "ad_iou": va["global"]["iou"], "zs_hd95": vz["global"]["hd95"], "ad_hd95": va["global"]["hd95"], "gain": va["global"]["dice"] - vz["global"]["dice"],
           "found": 365 / 553, "ad_yolo": ve["conditions"]["yolo_box"]["global"]["dice"], "zs_yolo": ve["conditions"]["zs_yolo"]["global"]["dice"], "end_to_end": ve["conditions"]["end_to_end"]["global"]["dice"]}
    print(f"{len(R)} polygons, {len(imgs)} radiographs\n{'':12s}{'validation':>11s}{'test':>9s}   95% CI (radiographs resampled)")
    for k, v in val.items(): s = S["All"][k]; print(f"{k:12s}{v:11.3f}{s['mean']:9.3f}   {s['ci'][0]:.3f} to {s['ci'][1]:.3f}  (n={s['n']})")
    for n in NAMES: s = S[n]; print(f"{n:18s} n={s['zs_dice']['n']:4d}  Dice {s['zs_dice']['mean']:.3f} -> {s['ad_dice']['mean']:.3f}  IoU {s['zs_iou']['mean']:.3f} -> {s['ad_iou']['mean']:.3f}  HD95 {s['zs_hd95']['mean']:.2f} -> {s['ad_hd95']['mean']:.2f} | found {s['found']['mean']:.1%}  YOLO box {s['ad_yolo']['mean']:.3f} (zs {s['zs_yolo']['mean']:.3f})  end-to-end {s['end_to_end']['mean']:.3f}")
    print("empty masks", S["empty_masks"], "| adapter better on", f"{S['All']['polygons_adapter_better']:.1%}", "| mean box IoU", round(S["mean_box_iou"], 3), "| class right when found", f"{S['class_right_when_found']:.1%}")


if __name__ == "__main__": stage1ci() if sys.argv[1:] == ["stage1ci"] else main()
