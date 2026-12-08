"""Raw DENTEX test labels (labelme, Turkish names) -> the COCO layout of the training file, plus YOLO labels."""
import json, os, re, unicodedata, zipfile, io, collections
from PIL import Image
CODE = os.path.dirname(os.path.abspath(__file__)); HERE = os.environ.get("TESTSET_RUN") or CODE      # HERE = run folder with data/ and results/
MAP = {"gömülü": 0, "çürük": 1, "lezyon": 2, "kanal": 3}                      # PLAN.md
OTHER = {"küretaj", "çekim", "kırık", "saglam"}
NAMES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
z = zipfile.ZipFile(f"{HERE}/data/test_data.zip")
X, YI, YL = f"{HERE}/data/dentex/xrays", f"{HERE}/yolo/images/val", f"{HERE}/yolo/labels/val"
for d in (X, YI, YL): os.makedirs(d, exist_ok=True)
images, anns, other, notes = [], [], [], collections.Counter()
for n in sorted((n for n in z.namelist() if n.endswith(".png")), key=lambda s: int(re.findall(r"\d+", s)[-1])):
    f = os.path.basename(n); stem = f[:-4]; raw = z.read(n)
    open(f"{X}/{f}", "wb").write(raw); W, H = Image.open(io.BytesIO(raw)).size
    iid = len(images) + 1; images.append({"id": iid, "file_name": f, "height": H, "width": W})
    j = json.loads(z.read(f"disease/label/{stem}.json")); lines = []
    if j.get("imageWidth") and (j["imageWidth"], j["imageHeight"]) != (W, H): notes["label size differs from image size"] += 1
    for s in j["shapes"]:
        _, name, q, t = re.match(r"^(\d+)-(.+)-(\d)(\d)$", unicodedata.normalize("NFC", s["label"].strip())).groups()
        P = [(min(max(round(x), 0), W), min(max(round(y), 0), H)) for x, y in s["points"]]
        if [(round(x), round(y)) for x, y in s["points"]] != P: notes["points clipped to the image"] += 1
        xs, ys = [p[0] for p in P], [p[1] for p in P]; x, y, w, h = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        assert name in MAP or name in OTHER, name
        assert len(P) >= 3 and w > 0 and h > 0, (f, s["label"])
        a = {"id": len(anns) + len(other) + 1, "image_id": iid, "bbox": [x, y, w, h], "segmentation": [[c for p in P for c in p]], "area": w * h, "iscrowd": 0,
             "category_id_1": int(q) - 1, "category_id_2": int(t) - 1, "raw": name}
        if name in MAP:
            a["category_id_3"] = MAP[name]; anns.append(a)
            lines.append(f"{MAP[name]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        else: other.append(a)
    open(f"{YL}/{stem}.txt", "w").write("\n".join(lines))
    if not os.path.lexists(f"{YI}/{f}"): os.symlink(os.path.relpath(f"{X}/{f}", YI), f"{YI}/{f}")
cat3 = [{"id": i, "name": n, "supercategory": n} for i, n in enumerate(NAMES)]
json.dump({"images": images, "annotations": anns, "categories_3": cat3}, open(f"{HERE}/data/dentex/test_quadrant_enumeration_disease.json", "w"))
json.dump(other, open(f"{HERE}/data/other_labels.json", "w"))
open(f"{HERE}/yolo/dentex_test.yaml", "w").write(f"path: '{HERE}/yolo'\ntrain: images/val\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
c = collections.Counter(NAMES[a["category_id_3"]] for a in anns)
print("radiographs", len(images), "| with a finding", len({a["image_id"] for a in anns}), "| polygons", len(anns), dict(c), "| left out", len(other), "|", dict(notes))
tr = json.load(open(f"{CODE}/../../../data/dentex/train_quadrant_enumeration_disease.json"))
known = {tuple(a["segmentation"][0]) for a in tr["annotations"]}
print("test polygons that also occur in the training file:", sum(tuple(a["segmentation"][0]) in known for a in anns + other))
