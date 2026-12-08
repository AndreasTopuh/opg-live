"""Checks named in PLAN.md.  (1) What the frozen detector calls each raw label (a look back at the mapping, not used to make it).
(2) Stage 1 with cekim (extraction) added to Deep Caries.  (3) Stage 2 on the 29 cekim polygons.  -> results/sensitivity.json"""
import json, os, shutil, collections
import eval_test as E
import cv2, numpy as np, torch
H = E.HERE; D = json.load(open(f"{H}/data/dentex/test_quadrant_enumeration_disease.json")); O = json.load(open(f"{H}/data/other_labels.json")); F = {i["id"]: i for i in D["images"]}; out = {}
Y = E.yolo(); by = collections.defaultdict(list)
for a in D["annotations"] + O: by[a["image_id"]].append(a)
T = collections.defaultdict(collections.Counter)
for i, L in by.items():
    r = Y.predict(cv2.imread(f"{H}/data/dentex/xrays/{F[i]['file_name']}"), imgsz=1024, conf=.25, verbose=False, device="cpu")[0]; B = [(b.xyxy[0].tolist(), int(b.cls)) for b in r.boxes]
    for a in L:
        x, y, w, h = a["bbox"]; v = [E.iou_xyxy(b, [x, y, x + w, y + h]) for b, _ in B]; k = int(np.argmax(v)) if v else -1
        T[a["raw"]][E.CLASS_NAMES[B[k][1]] if k >= 0 and v[k] >= .5 else "not found"] += 1
out["detector_class_per_raw_label"] = {k: dict(v) for k, v in T.items()}
for k, v in T.items(): n = sum(v.values()); print(f"{k:9s} n={n:4d}  " + "  ".join(f"{c} {m/n:.0%}" for c, m in v.most_common()))
L2 = f"{H}/yolo_cekim"; shutil.rmtree(L2, ignore_errors=True); os.makedirs(f"{L2}/images"); shutil.copytree(f"{H}/yolo/labels/val", f"{L2}/labels/val"); shutil.copytree(f"{H}/yolo/images/val", f"{L2}/images/val", symlinks=False)
cek = [a for a in O if a["raw"] == "çekim"]
for a in cek:
    i = F[a["image_id"]]; x, y, w, h = a["bbox"]; W_, H_ = i["width"], i["height"]
    with open(f"{L2}/labels/val/{i['file_name'][:-4]}.txt", "a") as f: f.write(f"\n3 {(x+w/2)/W_:.6f} {(y+h/2)/H_:.6f} {w/W_:.6f} {h/H_:.6f}")
open(f"{L2}/t.yaml", "w").write(open(f"{H}/yolo/dentex_test.yaml").read().replace(f"{H}/yolo'", f"{L2}'"))
r = Y.val(data=f"{L2}/t.yaml", imgsz=1024, device="cpu", workers=0, plots=False, verbose=False, project=f"{H}/results/yolo", name="cekim", exist_ok=True)
out["stage1_with_cekim"] = {"map50": float(r.box.map50), "map": float(r.box.map), "deep_caries_map50": float(r.box.class_result(list(r.box.ap_class_index).index(3))[2])}; shutil.rmtree(L2)
M = E.models(); rows = []
with torch.no_grad():
    for a in cek:
        i = F[a["image_id"]]; R = {"ann_id": a["id"], "image_id": i["id"], "img_file": i["file_name"], "img_path": f"{H}/data/dentex/xrays/{i['file_name']}", "bbox_xywh": a["bbox"], "segmentation": a["segmentation"], "cls": 3, "h": i["height"], "w": i["width"]}
        s = E.DentexLesionDataset([R])[0]; g = s["gt_mask"].numpy().astype(bool); rgb = cv2.cvtColor(cv2.imread(R["img_path"]), cv2.COLOR_BGR2RGB); o = {}
        for n, m in M.items(): m.set_image(rgb); o[n] = float(E.dice_iou(torch.sigmoid(E.decode_masks(m.use().model, m.features, s["box"].view(1, 1, 4), E.DEV))[0, 0].cpu().numpy() > .5, g)[0])
        rows.append(o)
out["stage2_cekim"] = {"n": len(rows), "zs": float(np.mean([r["zs"] for r in rows])), "ad": float(np.mean([r["ad"] for r in rows]))}
json.dump(out, open(f"{H}/results/sensitivity.json", "w"), indent=1, ensure_ascii=False); print({k: v for k, v in out.items() if k != "detector_class_per_raw_label"})
