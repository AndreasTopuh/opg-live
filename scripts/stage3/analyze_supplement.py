"""
Supplementary Stage-3 analyses (no API calls):

  1. HR threshold sensitivity      HR per arm at lexical-support thresholds 0.25/0.35/0.45
  2. CTC on claim rows only         refusal text can mention neighbouring teeth too
  3. refusal by arm x class x correctness
  4. paired McNemar-style counts    per detection: which arms refused

  python analyze_supplement.py --inp sonnet55_v3.jsonl --kb <kb_dir> --out supplement.json
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from llm_gpt import _parse_json
from metrics import contamination, hallucination_rate_v3, is_refusal, kb_by_id

ARMS = ["bbox", "mask", "hybrid"]


def run(a):
    rows = [json.loads(l) for l in open(a.inp)]
    kb = kb_by_id(json.load(open(f"{a.kb}/kb_meta.json")))
    out = {}

    # 1. HR sensitivity
    sens = {}
    for thr in (0.25, 0.35, 0.45):
        sens[str(thr)] = {}
        for arm in ARMS:
            v = []
            for r in rows:
                if r["arm"] != arm:
                    continue
                f = (_parse_json(r["raw"]) or {}).get("findings", [])
                hr, _, n = hallucination_rate_v3(f, kb, thr)
                if hr is not None:
                    v.append(hr)
            sens[str(thr)][arm] = round(float(np.mean(v)), 4) if v else None
    out["hr_threshold_sensitivity"] = sens

    # 2. CTC on claim rows only (rows that are not refusals)
    ctc = {}
    for arm in ARMS:
        c = [r for r in rows if r["arm"] == arm and not r["refused"]]
        ctc[arm] = {"n_claim_rows": len(c),
                    "ctc": round(float(np.mean([r["CTC"] for r in c])), 4) if c else None,
                    "ctc_all_rows": round(float(np.mean([r["CTC"] for r in rows if r["arm"] == arm])), 4)}
    out["ctc_claims_only"] = ctc

    # 3. refusal by arm x class x correctness
    tab = defaultdict(dict)
    for cls in sorted({r["pred_cls_name"] for r in rows}):
        for arm in ARMS:
            for ok in (True, False):
                s = [r for r in rows if r["pred_cls_name"] == cls and r["arm"] == arm
                     and bool(r.get("correct_dx")) == ok]
                tab[cls][f"{arm}_{'correct' if ok else 'wrong'}"] = (
                    f"{sum(r['refused'] for r in s)}/{len(s)}")
    out["refusal_by_class_arm_correctness"] = tab

    # 4. per-detection refusal pattern across arms
    by = defaultdict(dict)
    for r in rows:
        by[r["det_id"]][r["arm"]] = r["refused"]
    pat = defaultdict(int)
    for d, v in by.items():
        pat["".join("R" if v[x] else "-" for x in ARMS)] += 1
    out["refusal_pattern_bbox_mask_hybrid"] = dict(sorted(pat.items(), key=lambda kv: -kv[1]))

    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--kb", required=True)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
