"""
Final Stage-3 experiment (December 2026): 135 detections x 3 arms, one model,
sent through the Anthropic Message Batches API. Design and tests are fixed in
<run>/PLAN.md, written before the first call.

  prepare   re-render the three arms from the stored Stage-1/Stage-2 crops (no GPU):
              bbox    the crop
              mask    the crop with every pixel outside the Stage-2 mask set to black
              hybrid  the crop with the mask tinted red
            All three are enlarged by the same factor (long side 1024 px, Lanczos).
            The tooth number is the Stage-1b prediction with the geometric side rule
            used by the demo, for every detection (never the ground truth).
  submit    build the prompts and send them (--condition main | score, --limit N)
  collect   wait for the batches, save every raw reply, score it
  cost      tokens and USD of everything collected so far

  python final_run.py prepare --run <dir> --src <old artifacts dir> --dentex <json>
  python final_run.py submit  --run <dir> --condition main --name pilot --limit 10
  python final_run.py collect --run <dir> --name pilot
"""
import argparse
import base64
import json
import os
import time

import cv2
import numpy as np

from llm_gpt import _load_dotenv
from metrics import final_metrics, kb_by_id
from prompt_builder import FINAL_SCHEMA, build_prompt_final

ARMS = ["bbox", "mask", "hybrid"]
MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 4000
TAU = 0.45
K, K_OTHER = 8, 2            # entries per prompt, of which from outside the proposed class
DEFINITION = {"Caries": "caries_01", "Deep Caries": "deepcaries_01",
              "Periapical Lesion": "periapical_01", "Impacted": "impacted_01"}   # always shown
LONG_SIDE = 1024
MASK_ALPHA = 0.45            # as make_artifacts.ALPHA
MASK_ID = "region_1"         # same for every detection: det_id carries the file name and the
                             # rank of the detection by score, neither of which the model may see
PRICE = {"claude-opus-5-5": (4.0, 20.0)}   # USD per million tokens, list price
BATCH_DISCOUNT = 0.5
MAX_BATCH_BYTES = 180_000_000              # API limit is 256 MB per batch


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


# ---------------------------------------------------------------- prepare
def recover_mask(box_img, mask_img, hybrid_img):
    """The Stage-2 mask, read back from the stored renders.

    The old mask arm kept pixels inside the mask and multiplied the rest by 0.25,
    so inside = unchanged. Pixels darker than 4 look the same either way; for those
    the hybrid render decides (the red tint changes them only inside the mask).
    """
    a, b, c = (x.astype(int) for x in (box_img, mask_img, hybrid_img))
    return np.where(a.max(2) >= 4, (a == b).all(2), np.abs(c - a).sum(2) > 0)


def side_corrected_fdi(fdi, bbox, img_width):
    """Demo rule (fdi_assign.correct_side) for one detection: keep arch and position,
    set left/right from the box centre against the image midline."""
    if not fdi:
        return None
    on_left = (bbox[0] + bbox[2]) / 2 < img_width / 2        # image left = patient's right
    if fdi[0] in "12":
        return ("1" if on_left else "2") + fdi[1]
    return ("4" if on_left else "3") + fdi[1]


def prepare(a):
    man = jl(f"{a.src}/manifest.jsonl")
    width = {i["file_name"]: i["width"] for i in json.load(open(a.dentex))["images"]}
    for arm in ARMS:
        os.makedirs(f"{a.run}/artifacts/{arm}", exist_ok=True)
    out, exact = [], 0
    for m in man:
        src = {k: cv2.imread(f"{a.src}/{m['artifacts'][k]}") for k in ARMS}
        mask = recover_mask(src["bbox"], src["mask"], src["hybrid"])
        assert int(mask.sum()) == m["mask_area_px"], (m["det_id"], "mask not recovered exactly")
        exact += 1
        grey = src["bbox"][:, :, 0]
        assert (src["bbox"] == grey[:, :, None]).all(), (m["det_id"], "crop is not greyscale")

        f = LONG_SIDE / max(grey.shape)
        size = (round(grey.shape[1] * f), round(grey.shape[0] * f))
        img = cv2.resize(grey, size, interpolation=cv2.INTER_LANCZOS4)
        big = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5

        black = np.where(big, img, 0).astype(np.uint8)
        tint = cv2.merge([img, img, img]).astype(np.float32)
        tint[:, :, 2] += big * 255 * MASK_ALPHA                # red channel (BGR)
        tint = np.clip(np.rint(tint), 0, 255).astype(np.uint8)

        for arm, im in (("bbox", img), ("mask", black), ("hybrid", tint)):
            cv2.imwrite(f"{a.run}/artifacts/{arm}/{m['det_id']}.png", im,
                        [cv2.IMWRITE_PNG_COMPRESSION, 9])
        out.append({**m, "prompt_fdi": side_corrected_fdi(m["pred_fdi"], m["bbox_xyxy"],
                                                          width[m["img_file"]]),
                    "scale": round(f, 4), "size": list(size)})
    with open(f"{a.run}/artifacts/manifest.jsonl", "w") as fo:
        for m in out:
            fo.write(json.dumps(m) + "\n")
    print(f"{len(out)} detections x 3 arms rendered; masks recovered exactly: {exact}/{len(out)}")


# ---------------------------------------------------------------- submit
def build_requests(a):
    from retriever import Retriever, tooth_queries
    man = jl(f"{a.run}/artifacts/manifest.jsonl")
    if a.limit:
        man = man[: a.limit]
    retr, cache, reqs = Retriever(f"{a.run}/kb"), {}, []
    for m in man:
        dis = m["pred_cls_name"]
        q = tuple(tooth_queries(dis, m["prompt_fdi"]))          # class and tooth, same for all arms
        if q not in cache:
            cache[q] = retr.search(list(q), k=K, disease=dis, reserve_other=K_OTHER,
                                   always=(DEFINITION[dis],))
        for arm in a.arms.split(","):
            reqs.append({
                "custom_id": f"{m['det_id']}__{arm}", "det_id": m["det_id"], "arm": arm,
                "retrieved": [c["id"] for c in cache[q]],
                "prompt": build_prompt_final(arm, dis, m["prompt_fdi"], cache[q], MASK_ID,
                                             score=m["conf"] if a.condition == "score" else None,
                                             tau=TAU),
                "image": f"artifacts/{arm}/{m['det_id']}.png"})
    return reqs


def params(run, r, max_tokens):
    b64 = base64.standard_b64encode(open(f"{run}/{r['image']}", "rb").read()).decode()
    return {
        "model": MODEL, "max_tokens": max_tokens,
        "output_config": {"effort": EFFORT,
                          "format": {"type": "json_schema", "schema": FINAL_SCHEMA}},
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "text", "text": r["prompt"]}]}]}


def client():
    import anthropic
    _load_dotenv()
    return anthropic.Anthropic(timeout=600)


def send(a, reqs, max_tokens=MAX_TOKENS):
    c, ids, chunk, size = client(), [], [], 0

    def flush():
        nonlocal chunk, size
        if chunk:
            b = c.messages.batches.create(requests=chunk)
            ids.append(b.id)
            print(f"  sent {len(chunk)} requests ({size / 1e6:.0f} MB) -> {b.id}", flush=True)
        chunk, size = [], 0

    for r in reqs:
        p = params(a.run, r, max_tokens)
        n = len(p["messages"][0]["content"][0]["source"]["data"]) + len(r["prompt"]) + 3000
        if size + n > MAX_BATCH_BYTES:
            flush()
        chunk.append({"custom_id": r["custom_id"], "params": p})
        size += n
    flush()
    return ids


def submit(a):
    state = f"{a.run}/requests/{a.name}.json"
    assert not os.path.exists(state), f"{state} exists: this run was already sent"
    reqs = build_requests(a)
    os.makedirs(f"{a.run}/requests", exist_ok=True)
    if a.dry_run:
        print(f"{len(reqs)} requests built (dry run)")
        return
    ids = send(a, reqs)
    json.dump({"name": a.name, "condition": a.condition, "model": MODEL, "effort": EFFORT,
               "max_tokens": MAX_TOKENS, "sent": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "batches": ids, "requests": reqs}, open(state, "w"), indent=1)
    print(f"{len(reqs)} requests sent as '{a.name}' ({a.condition})")


# ---------------------------------------------------------------- collect
def fetch(c, ids, wait):
    out = {}
    for bid in ids:
        while True:
            b = c.messages.batches.retrieve(bid)
            if b.processing_status == "ended":
                break
            if not wait:
                print(f"{bid}: {b.processing_status} {b.request_counts}")
                return None
            time.sleep(20)
        for r in c.messages.batches.results(bid):
            out[r.custom_id] = r.result.to_dict()
    return out


def usable(res):
    """(parsed, None) or (None, reason)."""
    if res["type"] != "succeeded":
        return None, res["type"]
    msg = res["message"]
    if msg["stop_reason"] != "end_turn":
        return None, msg["stop_reason"]
    try:
        p = json.loads("".join(b["text"] for b in msg["content"] if b["type"] == "text"))
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not p["findings"] or not 0 <= p["probability"] <= 1:
        return None, "out_of_range"
    return p, None


def collect(a):
    c, st = client(), json.load(open(f"{a.run}/requests/{a.name}.json"))
    got = fetch(c, st["batches"], a.wait)
    if got is None:
        return
    os.makedirs(f"{a.run}/raw", exist_ok=True)
    os.makedirs(f"{a.run}/results", exist_ok=True)
    by = {r["custom_id"]: r for r in st["requests"]}
    with open(f"{a.run}/raw/{a.name}.jsonl", "w") as f:
        for k, v in got.items():
            f.write(json.dumps({"custom_id": k, "attempt": 1, "result": v}) + "\n")

    bad = [k for k in by if k not in got or usable(got[k])[0] is None]
    if bad and not a.no_retry:                                 # plan: one further request
        print(f"re-requesting {len(bad)}:", {k: usable(got[k])[1] if k in got else "missing" for k in bad})
        again = fetch(c, send(a, [by[k] for k in bad], max_tokens=2 * MAX_TOKENS), True)
        with open(f"{a.run}/raw/{a.name}.jsonl", "a") as f:
            for k, v in again.items():
                f.write(json.dumps({"custom_id": k, "attempt": 2, "result": v}) + "\n")
                got[k] = v

    man = {m["det_id"]: m for m in jl(f"{a.run}/artifacts/manifest.jsonl")}
    kb = kb_by_id(json.load(open(f"{a.run}/kb/kb_meta.json", encoding="utf-8")))
    n_ok = 0
    with open(f"{a.run}/results/{a.name}.jsonl", "w") as f:
        for k, r in by.items():
            m = man[r["det_id"]]
            parsed, why = usable(got[k]) if k in got else (None, "missing")
            row = {"det_id": r["det_id"], "arm": r["arm"], "condition": st["condition"],
                   "pred_cls_name": m["pred_cls_name"], "correct_dx": m["correct"],
                   "conf": m["conf"], "prompt_fdi": m["prompt_fdi"], "retrieved": r["retrieved"],
                   "parsed_ok": parsed is not None, "failure": why}
            if k in got and got[k]["type"] == "succeeded":
                msg = got[k]["message"]
                row.update(served_model=msg["model"], stop_reason=msg["stop_reason"],
                           prompt_tokens=msg["usage"]["input_tokens"],
                           completion_tokens=msg["usage"]["output_tokens"])
            if parsed:
                n_ok += 1
                row.update(final_metrics(parsed, kb, MASK_ID, m["prompt_fdi"], m["pred_cls_name"]))
                row["parsed"] = parsed
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{a.name}: {n_ok}/{len(by)} usable replies -> results/{a.name}.jsonl")
    cost(a)


def cost(a):
    tot = 0.0
    for fn in sorted(os.listdir(f"{a.run}/raw")):
        i = o = n = 0
        for r in jl(f"{a.run}/raw/{fn}"):
            if r["result"]["type"] == "succeeded":
                u = r["result"]["message"]["usage"]
                i += u["input_tokens"]
                o += u["output_tokens"]
                n += 1
        pi, po = PRICE[MODEL]
        usd = (i * pi + o * po) / 1e6 * BATCH_DISCOUNT
        tot += usd
        if n:
            print(f"{fn:24s} {n:4d} replies  in {i / n:6.0f}  out {o / n:6.0f} tokens/reply  USD {usd:.3f}")
    print(f"total so far: USD {tot:.3f} (batch price)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "submit", "collect", "cost"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--src", default="")
    ap.add_argument("--dentex", default="")
    ap.add_argument("--name", default="main")
    ap.add_argument("--condition", choices=["main", "score"], default="main")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--no_retry", action="store_true")
    args = ap.parse_args()
    {"prepare": prepare, "submit": submit, "collect": collect, "cost": cost}[args.cmd](args)
