"""
OPG-Live MVP pipeline: load the trained checkpoints and run an uploaded OPG
through Stage 1 (YOLO disease + YOLO FDI) -> Stage 2 (SAM+adapter mask) ->
Stage 3 (optional Claude Sonnet 5.5 explanation per click, with the crop window
and knowledge base of the thesis experiment, but its own prompt).

Designed to run on Colab (GPU + Drive checkpoints). Analysis results are cached
in-memory by id so the click-to-explain endpoint reuses the computed masks.
"""
import base64
import os
import sys
import uuid

import cv2
import numpy as np
import torch

# make stage1/stage2/stage3 modules importable
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # OPG-Live/
for _d in ("stage1", "stage2", "stage3"):
    sys.path.insert(0, os.path.join(_ROOT, "scripts", _d))

from fdi_assign import EnumFDI, correct_side                  # stage1
from make_artifacts import iou_xyxy, load_sam, render_arms            # stage3 helpers
from make_overview import COLORS                             # stage3 (per-class colours)

CLASS_NAMES = {0: "Impacted", 1: "Caries", 2: "Periapical Lesion", 3: "Deep Caries"}
ARM_MARGIN = 0.25   # crop margin, as make_artifacts.py --margin (thesis experiment)
SCORE_FLOOR = 0.01  # low threshold used only to read every class's score at a tooth

# in-memory cache of analyses: id -> {"img": bgr, "dets": [...]}
_CACHE = {}


def _png_b64(img_bgr):
    ok, buf = cv2.imencode(".png", img_bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def _jpg_b64(img_bgr, q=85):
    # JPEG for the large display views — far smaller payload than PNG, which
    # matters a lot over the Colab tunnel (5 full-image views per analyze).
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def _compose_view(img_bgr, dets, arm):
    """Whole-image rendering of ALL lesions for one grounding arm (no text).
    Mirrors the 3-arm artifacts: bbox = boxes only, mask = SAM masks only,
    hybrid = box + mask. Colours are per-class (COLORS)."""
    out = img_bgr.copy()
    if arm in ("mask", "hybrid"):
        ov = img_bgr.copy()
        for d in dets:
            ov[d["mask"] > 0] = COLORS.get(d["cls"], (0, 255, 0))
        out = cv2.addWeighted(ov, 0.45, img_bgr, 0.55, 0)
    if arm in ("bbox", "hybrid"):
        for d in dets:
            x0, y0, x1, y1 = d["bbox"]
            cv2.rectangle(out, (x0, y0), (x1, y1), COLORS.get(d["cls"], (0, 255, 0)), 2)
    return out


class OPGPipeline:
    def __init__(self, drive, conf=0.3, imgsz=1024, device=None):
        from ultralytics import YOLO

        # device auto: CUDA only if it has enough VRAM for SAM ViT-H (~7-8GB),
        # otherwise CPU (e.g. a 4GB laptop GPU). Override with env OPG_DEVICE.
        if device is None:
            device = os.environ.get("OPG_DEVICE")
        if device is None:
            device = "cpu"
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info()
                device = "cuda" if free / 1e9 > 6 else "cpu"
        self.device = device
        ckpt = f"{drive}/checkpoints"
        self.conf = conf
        self.imgsz = imgsz
        self.disease = YOLO(f"{ckpt}/yolov8_dentex.pt")
        self.enum = EnumFDI(self._first_existing(
            f"{ckpt}/yolov8_enum.pt", f"{ckpt}/yolo8_enum.pt"), imgsz, conf)
        self.predictor = load_sam(f"{ckpt}/sam_vit_h_4b8939.pth",
                                  f"{ckpt}/adapter_best.pth", device)
        self.drive = drive
        # KB embeddings: <drive>/data/kb (Colab/Drive layout) or OPG-Live/data/kb (laptop)
        self.kb_dir = self._first_existing(
            f"{drive}/data/kb/kb_embeddings.npy", os.path.join(_ROOT, "data", "kb", "kb_embeddings.npy"))
        self.kb_dir = os.path.dirname(self.kb_dir)
        self._retr = None
        self._client = None
        print(f"OPGPipeline ready on '{device}' (YOLO disease + YOLO FDI + SAM adapter).")

    @staticmethod
    def _first_existing(*paths):
        for p in paths:
            if os.path.exists(p):
                return p
        return paths[0]

    # ---------- Stage 1+2: analyse an uploaded OPG ----------
    def analyze(self, img_bgr):
        # One pass at a very low threshold: boxes >= self.conf are the findings shown
        # (identical to predicting at self.conf, since NMS keeps the highest boxes);
        # the low-score boxes are kept only to report every class's score per tooth.
        res = self.disease.predict(img_bgr, imgsz=self.imgsz, conf=SCORE_FLOOR, verbose=False)[0]
        cand = [([float(v) for v in b.xyxy[0].tolist()], int(b.cls), float(b.conf)) for b in res.boxes]
        # tooth (FDI) detections — predict on the array directly
        eres = self.enum.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        teeth = [([float(v) for v in b.xyxy[0].tolist()], str(eres.names[int(b.cls)]), float(b.conf))
                 for b in eres.boxes]
        teeth = correct_side(teeth, img_bgr.shape[1])   # fix left/right quadrant (see fdi_assign.py)

        self.predictor.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        overlay = img_bgr.copy()
        dets = []
        shown = [c for c in cand if c[2] >= self.conf]
        for i, (fbox, cls, conf) in enumerate(shown):
            box = [int(v) for v in fbox]
            # detector score of each disease class at this tooth (max over boxes with IoU >= 0.5)
            class_scores = {CLASS_NAMES[k]: round(max([c2 for b2, k2, c2 in cand
                                                       if k2 == k and iou_xyxy(b2, fbox) >= 0.5] or [0.0]), 3)
                            for k in CLASS_NAMES}
            with torch.no_grad():
                masks, scores, _ = self.predictor.predict(box=np.array(box), multimask_output=False)
            mask = masks[0].astype(np.uint8)
            fdi = EnumFDI.assign(box, teeth)
            overlay[mask > 0] = COLORS.get(cls, (0, 255, 0))
            dets.append({"idx": i, "cls": cls, "disease": CLASS_NAMES[cls], "conf": round(conf, 3),
                         "bbox": box, "fdi": fdi, "mask": mask, "sam_score": round(float(scores[0]), 3),
                         "class_scores": class_scores})

        # blended overview + labels
        ov = cv2.addWeighted(overlay, 0.45, img_bgr, 0.55, 0)
        for d in dets:
            x0, y0, x1, y1 = d["bbox"]
            color = COLORS.get(d["cls"], (0, 255, 0))
            cv2.rectangle(ov, (x0, y0), (x1, y1), color, 2)
            lbl = (f"Q:{d['fdi'][0]} N:{d['fdi'][1]} " if d["fdi"] and len(d["fdi"]) == 2 else "") + \
                  f"{d['disease']} {d['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(ov, (x0, y0 - th - 8), (x0 + tw + 4, y0), color, -1)
            cv2.putText(ov, lbl, (x0 + 2, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # map every tooth box to a disease detection (if one sits inside it)
        from fdi_assign import containment
        tooth_regions = []
        # A finding is shown on ONE tooth: the tooth whose FDI it was assigned (best
        # containment). Matching every tooth box that contains it double-counted a
        # finding whenever the enumeration detector put two labels on one tooth.
        claimed = set()
        for tbox, fdi, tconf in teeth:
            match = next((d for d in dets if d["fdi"] == fdi and d["idx"] not in claimed
                          and containment(d["bbox"], tbox) >= 0.4), None)
            if match is not None:
                claimed.add(match["idx"])
            tooth_regions.append({
                "fdi": fdi, "box": [int(v) for v in tbox], "conf": round(tconf, 3),
                "has_disease": match is not None,
                "disease": match["disease"] if match else None,
                "det_idx": match["idx"] if match else None,
            })

        H, W = img_bgr.shape[:2]
        aid = uuid.uuid4().hex[:8]
        _CACHE[aid] = {"img": img_bgr, "dets": dets}
        findings = [{"idx": d["idx"], "disease": d["disease"], "fdi": d["fdi"],
                     "conf": d["conf"], "bbox": d["bbox"], "class_scores": d["class_scores"]} for d in dets]
        # whole-image renderings the UI toggles between (3-arm + raw + overview),
        # JPEG to keep the response small over the tunnel.
        views = {
            "raw": _jpg_b64(img_bgr),
            "bbox": _jpg_b64(_compose_view(img_bgr, dets, "bbox")),
            "mask": _jpg_b64(_compose_view(img_bgr, dets, "mask")),
            "hybrid": _jpg_b64(_compose_view(img_bgr, dets, "hybrid")),
            "overview": _jpg_b64(ov),
        }
        return {"id": aid, "width": W, "height": H,
                "teeth": tooth_regions, "views": views, "findings": findings}

    # ---------- Stage 2 view: segment one clicked tooth ----------
    def segment(self, aid, idx):
        if aid not in _CACHE:
            return {"error": "analysis expired; re-upload"}
        d = next((x for x in _CACHE[aid]["dets"] if x["idx"] == idx), None)
        if d is None:
            return {"error": "finding not found"}
        img = _CACHE[aid]["img"]
        mask, box = d["mask"], d["bbox"]
        color = COLORS.get(d["cls"], (0, 255, 0))

        # full OPG with ONLY this lesion's mask highlighted + box + label
        overlay = img.copy()
        overlay[mask > 0] = color
        view = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
        x0, y0, x1, y1 = box
        cv2.rectangle(view, (x0, y0), (x1, y1), color, 2)
        lbl = (f"FDI {d['fdi']} " if d["fdi"] else "") + d["disease"]
        cv2.putText(view, lbl, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # zoomed crop around the lesion (padded)
        H, W = img.shape[:2]
        pad = 35
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
        crop = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)[cy0:cy1, cx0:cx1]

        # transparent full-size mask PNG (for in-place overlay on the canvas)
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[mask > 0, :3] = color
        rgba[mask > 0, 3] = 170
        return {"view": _png_b64(view), "crop": _png_b64(crop), "overlay": _png_b64(rgba),
                "box": d["bbox"],
                "disease": d["disease"], "fdi": d["fdi"], "conf": d["conf"],
                "class_scores": d.get("class_scores", {}),
                "mask_area_px": int(mask.sum()), "sam_score": d["sam_score"]}

    # ---------- Stage 3: explain one finding (click-to-explain, optional) ----------
    def explain(self, aid, idx, arm="hybrid"):
        """Demo version of Stage 3. Crop window (25% margin) and knowledge base as in the thesis
        experiment (scripts/stage3/final_run.py); simpler retrieval (k=5, 1 out-of-class slot),
        its own prompt, Claude Sonnet 5.5 by default. The detector score is kept out of the prompt
        since 8 Dec 2026: in the experiment the model followed it (thesis, Section 5.4.5)."""
        if aid not in _CACHE:
            return {"error": "analysis expired; re-upload"}
        if arm not in ("bbox", "mask", "hybrid"):
            return {"error": f"unknown arm '{arm}'"}
        entry = _CACHE[aid]
        d = next((x for x in entry["dets"] if x["idx"] == idx), None)
        if d is None:
            return {"error": "finding not found"}

        img, box, mask = entry["img"], np.array(d["bbox"]), d["mask"]
        art = render_arms(img, box, mask, "crop", ARM_MARGIN)[arm]

        from llm_gpt import DEFAULT_MODEL, _load_dotenv
        _load_dotenv()
        model = os.environ.get("STAGE3_MODEL", DEFAULT_MODEL)
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENROUTER_API_KEY")):
            return {"artifact": _png_b64(art), "arm": arm,
                    "error": "no API key: set ANTHROPIC_API_KEY (or OPENROUTER_API_KEY) in OPG-Live/.env"}
        try:
            if self._retr is None:
                from llm_gpt import get_client
                from retriever import Retriever
                self._retr = Retriever(self.kb_dir)
                self._client = get_client()
            import tempfile

            from llm_gpt import LAST_META
            from llm_gpt import explain as llm_explain
            from prompt_builder import build_prompt
            from retriever import aspect_queries

            chunks = self._retr.search(aspect_queries(d["disease"]), k=5,
                                       disease=d["disease"], reserve_other=1)
            tmp = os.path.join(tempfile.gettempdir(), f"{aid}_{idx}_{arm}.png")
            cv2.imwrite(tmp, art)
            prompt = build_prompt(arm, d["disease"], d["fdi"], chunks, f"{aid}_{idx}",
                                  render="crop", conf=None)
            # this rule of build_prompt() refers to the score line that is left out
            prompt = prompt.replace(", and lower it further when the detector confidence above is weak", "")
            parsed, raw = llm_explain(self._client, prompt, tmp, model=model, max_tokens=2000)
            return {"artifact": _png_b64(art), "arm": arm, "model": LAST_META.get("served_model", model),
                    "findings_json": parsed, "raw": raw,
                    "retrieved": [{"id": c["id"], "source": c.get("source")} for c in chunks]}
        except Exception as e:
            return {"artifact": _png_b64(art), "arm": arm, "error": f"explain failed: {e}"}
