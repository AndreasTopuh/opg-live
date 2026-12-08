"""Stages 1 and 2 on the official DENTEX test set, with the functions behind Tables 5.1, 5.2 and 5.4.
  python eval_test.py check          reproduce stored GPU results on six known validation radiographs
  python eval_test.py stage1         Ultralytics val -> results/stage1.json
  python eval_test.py stage2         per polygon -> results/stage2.jsonl (can be resumed)
The image is encoded once per radiograph and model; eval_segmentation.py encodes it once per polygon, with the same result."""
import json, os, sys, time
from collections import defaultdict
import cv2, numpy as np, torch
CODE = os.path.dirname(os.path.abspath(__file__)); HERE = os.environ.get("TESTSET_RUN") or CODE      # HERE = run folder with data/ and results/
REPO = os.path.join(CODE, "../../.."); CK = f"{REPO}/checkpoints"
os.environ["YOLO_CONFIG_DIR"] = f"{HERE}/results/ultralytics_config"; os.makedirs(os.environ["YOLO_CONFIG_DIR"], exist_ok=True)
sys.path.insert(0, f"{HERE}/ultralytics_8.4.72"); sys.path.insert(0, CODE)          # version behind Table 5.1
import x86_resize; x86_resize.install()                                             # noqa: E402  same resize as on SageMaker
for d in ("stage1", "stage2", "stage3"): sys.path.insert(0, f"{REPO}/scripts/{d}")
from segment_anything import SamPredictor, sam_model_registry                      # noqa: E402
from dentex_dataset import CLASS_NAMES, DentexLesionDataset, load_records, poly_to_mask   # noqa: E402
from eval_segmentation import dice_iou, hd95                                       # noqa: E402
from make_artifacts import iou_xyxy                                                # noqa: E402
from sam_adapter import inject_adapters, load_adapter_state                        # noqa: E402
from train_adapter import decode_masks, run_image_encoder                          # noqa: E402
DEV = os.environ.get("DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")


def dice(a, b):
    a, b = a > 0, b > 0; s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


class Arm(SamPredictor):
    """Zero-shot SAM and the adapter share the frozen encoder weights, so one model in memory serves both:
    the block forward (with or without adapters) and the mask decoder are switched before every use."""
    def __init__(self, sam, forwards, decoder):
        super().__init__(sam); self.forwards, self.decoder = forwards, decoder

    def use(self):
        for blk, f in zip(self.model.image_encoder.blocks, self.forwards): blk.forward = f
        self.model.mask_decoder = self.decoder
        return self

    def set_image(self, *a, **k): self.use(); return super().set_image(*a, **k)

    def predict(self, *a, **k): self.use(); return super().predict(*a, **k)


def models():
    import copy, types
    from segment_anything.modeling.image_encoder import Block
    sam = sam_model_registry["vit_h"](checkpoint=f"{CK}/sam_vit_h_4b8939.pth"); plain = copy.deepcopy(sam.mask_decoder)
    inject_adapters(sam); st = torch.load(f"{CK}/adapter_best.pth", map_location="cpu", weights_only=False); load_adapter_state(sam, st["state"]); print("adapter epoch", st["epoch"], "Dice", float(st["dice"]))
    sam.to(DEV).eval(); plain.to(DEV).eval(); B = sam.image_encoder.blocks
    return {"ad": Arm(sam, [b.forward for b in B], sam.mask_decoder), "zs": Arm(sam, [types.MethodType(Block.forward, b) for b in B], plain)}


def yolo():
    from ultralytics import YOLO
    return YOLO(f"{CK}/yolov8_dentex.pt")


@torch.no_grad()
def check():
    recs = load_records(f"{REPO}/data/dentex/train_quadrant_enumeration_disease.json", f"{HERE}/known"); by = {r["ann_id"]: r for r in recs}
    picks = json.load(open(f"{HERE}/../FINAL_PAPER_THESIS/04_Hasil_dan_Angka/qualitative_picks.json")); M = models(); Y = yolo()
    man = defaultdict(list)
    for l in open(f"{HERE}/../stage3_run_dec/artifacts/manifest.jsonl"): m = json.loads(l); man[m["img_file"]].append(m)
    worst = {"dice": 0.0, "box_px": 0.0, "conf": 0.0, "mask_area_%": 0.0}; n = 0
    for p in picks:
        r = by[p["ann_id"]]; rgb = cv2.cvtColor(cv2.imread(r["img_path"]), cv2.COLOR_BGR2RGB); gt = poly_to_mask(r["segmentation"], r["h"], r["w"]); x, y, w, h = r["bbox_xywh"]; t = time.time()
        for k, f in (("zs", "dice_zeroshot"), ("ad", "dice_adapter")):
            M[k].set_image(rgb); m, _, _ = M[k].predict(box=np.array([x, y, x + w, y + h]), multimask_output=False); d = dice(m[0], gt)
            worst["dice"] = max(worst["dice"], abs(d - p[f])); print(f"{p['img_file']} {k}: stored {p[f]:.4f}, here {d:.4f}")
        s = DentexLesionDataset([r])[0]                                    # training/evaluation code path on the same features
        f_ = run_image_encoder(M["ad"].use().model, {"image_1024": s["image_1024"][None]}, DEV); print("   encoder input of the two code paths differs by", float((f_ - M["ad"].features).abs().max()), f"| {time.time()-t:.1f} s")
    for f in sorted(man):
        if not os.path.exists(f"{HERE}/known/{f}"): continue
        img = cv2.imread(f"{HERE}/known/{f}"); res = Y.predict(f"{HERE}/known/{f}", imgsz=1024, conf=.25, verbose=False, device="cpu")[0]; M["ad"].set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for m in man[f]:
            b = res.boxes[int(m["det_id"].split("_")[-1])]; box = b.xyxy[0].tolist(); n += 1
            mk, _, _ = M["ad"].predict(box=np.array(box), multimask_output=False)
            worst["box_px"] = max(worst["box_px"], max(abs(u - v) for u, v in zip(box, m["bbox_xyxy"]))); worst["conf"] = max(worst["conf"], abs(float(b.conf) - m["conf"])); assert int(b.cls) == m["pred_cls"]
            worst["mask_area_%"] = max(worst["mask_area_%"], 100 * abs(int(mk.sum()) / m["mask_area_px"] - 1))
    print("device", DEV, "| detections compared", n, "| largest differences", {k: round(v, 4) for k, v in worst.items()})


def stage1():
    r = yolo().val(data=f"{HERE}/yolo/dentex_test.yaml", imgsz=1024, device="cpu", workers=0, plots=False, verbose=True, project=f"{HERE}/results/yolo", name="val", exist_ok=True)
    b = r.box; out = {"all": dict(precision=float(b.mp), recall=float(b.mr), map50=float(b.map50), map=float(b.map))}
    for i, c in enumerate(b.ap_class_index): p, q, a5, a = b.class_result(i); out[CLASS_NAMES[int(c)]] = dict(precision=float(p), recall=float(q), map50=float(a5), map=float(a))
    json.dump(out, open(f"{HERE}/results/stage1.json", "w"), indent=1); print(json.dumps(out, indent=1))


@torch.no_grad()
def stage2():
    recs = load_records(f"{HERE}/data/dentex/test_quadrant_enumeration_disease.json", f"{HERE}/data/dentex/xrays"); by = defaultdict(list)
    for r in recs: by[r["img_file"]].append(r)
    path = f"{HERE}/results/stage2.jsonl"; done = {json.loads(l)["img"] for l in open(path)} if os.path.exists(path) else set()
    M, Y = models(), yolo(); t0 = time.time(); todo = [f for f in sorted(by, key=lambda s: int(s.split("_")[1][:-4])) if f not in done]
    for k, f in enumerate(todo):
        rs = by[f]; img = cv2.imread(rs[0]["img_path"]); rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); det = Y.predict(img, imgsz=1024, conf=.25, verbose=False, device="cpu")[0]
        yb = [b.xyxy[0].tolist() for b in det.boxes]; yc = [int(b.cls) for b in det.boxes]; ys = [float(b.conf) for b in det.boxes]
        for m in M.values(): m.set_image(rgb)
        D = DentexLesionDataset(rs); rows = []
        for i, r in enumerate(rs):
            s = D[i]; g = s["gt_mask"].numpy().astype(bool); gt = poly_to_mask(r["segmentation"], r["h"], r["w"]); x, y, w, h = r["bbox_xywh"]; gb = [x, y, x + w, y + h]
            o = {"img": f, "ann_id": r["ann_id"], "cls": r["cls"], "area": w * h}
            for n, m in M.items():                                        # ground-truth box, 1024 canvas (Table 5.2)
                p = (torch.sigmoid(decode_masks(m.use().model, m.features, s["box"].view(1, 1, 4), DEV))[0, 0].cpu().numpy() > .5); d, j = dice_iou(p, g)
                o[n] = {"dice": float(d), "iou": float(j), "hd95": hd95(p, g)}
            m_, _, _ = M["ad"].predict(box=np.array(gb), multimask_output=False); o["ad"]["dice_full"] = dice(m_[0], gt)      # original resolution (Table 5.4)
            v = [iou_xyxy(b, gb) for b in yb]; b = int(np.argmax(v)) if v else -1
            if b >= 0 and v[b] >= .5:
                o["yolo"] = {"iou": v[b], "cls": yc[b], "conf": ys[b], **{n: dice(m.predict(box=np.array(yb[b]), multimask_output=False)[0][0], gt) for n, m in M.items()}}
            rows.append(o)
        with open(path, "a") as fo: fo.write("".join(json.dumps(o) + "\n" for o in rows))
        if (k + 1) % 10 == 0 or k + 1 == len(todo): print(f"{k+1}/{len(todo)} radiographs, {(time.time()-t0)/(k+1):.1f} s each", flush=True)


if __name__ == "__main__":
    {"check": check, "stage1": stage1, "stage2": stage2}[sys.argv[1]]()
