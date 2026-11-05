"""
Full Stage-3 analysis for one results file (metrics v3). Writes a JSON summary
that the thesis results ledger cites.

Sections
  1. per-arm means + 95% bootstrap CI   HR (claims only), GS, CTC, CIT, refusal
  2. paired tests                       Friedman (3 arms) + Wilcoxon, Bonferroni x3
  3. selective prediction               does the model refuse WRONG detections more
                                        than correct ones? (error-propagation guard)
  4. manipulation check                 cross-arm text similarity (difflib on the
                                        finding 'value' text -- reproduces the June
                                        0.881/0.876/0.866 exactly), all pairs and
                                        claim-only pairs
  5. per-class breakdown                H2-H5

  python analyze_run.py --inp results.jsonl --out summary.json
"""
import argparse
import difflib
import itertools
import json
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact, friedmanchisquare, wilcoxon

from llm_gpt import _parse_json

ARMS = ["bbox", "mask", "hybrid"]
METRICS = ["HR", "GS", "CTC", "CIT", "refused"]


def boot_ci(vals, n=10000, seed=0):
    v = np.asarray([x for x in vals if x is not None], float)
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(axis=1)
    return {"mean": round(float(v.mean()), 4), "lo": round(float(np.percentile(m, 2.5)), 4),
            "hi": round(float(np.percentile(m, 97.5)), 4), "n": int(len(v))}


def paired(rows, metric, cls=None):
    by = defaultdict(dict)
    for r in rows:
        if cls and r["pred_cls_name"] != cls:
            continue
        by[r["det_id"]][r["arm"]] = r.get(metric)
    M = [[float(by[d][a]) for a in ARMS] for d in by
         if all(a in by[d] and by[d][a] is not None for a in ARMS)]
    return np.array(M, float)


def tests(M):
    out = {"n_paired": int(M.shape[0])}
    if M.shape[0] < 3 or np.allclose(M, M[0, 0]):
        out["note"] = "too few pairs or no variance"
        return out
    try:
        s, p = friedmanchisquare(*[M[:, i] for i in range(3)])
        out["friedman"] = {"chi2": round(float(s), 3), "p": round(float(p), 4)}
    except ValueError as e:
        out["friedman"] = {"error": str(e)}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        k = f"{ARMS[i]}_vs_{ARMS[j]}"
        try:
            w, p = wilcoxon(M[:, i], M[:, j])
            out[k] = {"W": round(float(w), 1), "p": round(float(p), 4),
                      "p_bonf": round(min(1.0, float(p) * 3), 4)}
        except ValueError:
            out[k] = {"note": "all differences zero"}
    return out


def text_of(r):
    p = _parse_json(r.get("raw")) or {}
    return " ".join(str(f.get("value", "")) for f in p.get("findings", []))


def similarity(rows):
    by = defaultdict(dict)
    for r in rows:
        by[r["det_id"]][r["arm"]] = r
    full = {d: a for d, a in by.items() if all(x in a for x in ARMS)}
    res = {}
    for name, keep in [("all", lambda a, b: True),
                       ("claims_only", lambda a, b: not a["refused"] and not b["refused"])]:
        pair_stats, allv = {}, []
        for x, y in itertools.combinations(ARMS, 2):
            s = [difflib.SequenceMatcher(None, text_of(v[x]), text_of(v[y])).ratio()
                 for v in full.values() if keep(v[x], v[y])]
            ident = sum(text_of(v[x]) == text_of(v[y]) for v in full.values() if keep(v[x], v[y]))
            pair_stats[f"{x}_{y}"] = {"mean": round(float(np.mean(s)), 3) if s else None,
                                      "identical": ident, "n": len(s)}
            allv += s
        pair_stats["overall"] = round(float(np.mean(allv)), 3) if allv else None
        res[name] = pair_stats
    return res


def selective(rows):
    """Refusal as an abstention decision. A 'good' guard refuses wrong
    detections (correct_dx False) and accepts correct ones."""
    out = {}
    for arm in ARMS + ["all"]:
        a = [r for r in rows if arm == "all" or r["arm"] == arm]
        cor = [r for r in a if r.get("correct_dx")]
        wr = [r for r in a if not r.get("correct_dx")]
        rc = sum(r["refused"] for r in cor)
        rw = sum(r["refused"] for r in wr)
        acc_kept = [r.get("correct_dx") for r in a if not r["refused"]]
        o = {
            "n_correct": len(cor), "n_wrong": len(wr),
            "refuse_rate_correct": round(rc / len(cor), 4) if cor else None,
            "refuse_rate_wrong": round(rw / len(wr), 4) if wr else None,
            "precision_all": round(len(cor) / len(a), 4) if a else None,
            "precision_after_guard": round(float(np.mean(acc_kept)), 4) if acc_kept else None,
            "coverage": round(len(acc_kept) / len(a), 4) if a else None,
        }
        if cor and wr:
            _, p = fisher_exact([[rw, len(wr) - rw], [rc, len(cor) - rc]])
            o["fisher_p"] = round(float(p), 5)
        out[arm] = o
    return out


def run(args):
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8")]
    S = {"file": args.inp, "rows": len(rows),
         "parsed_ok": sum(r["parsed_ok"] for r in rows),
         "served_models": sorted({str(r.get("served_model")) for r in rows}),
         "detections": len({r["det_id"] for r in rows}),
         "tokens_in_mean": round(float(np.mean([r.get("prompt_tokens") or 0 for r in rows])), 1),
         "tokens_out_mean": round(float(np.mean([r.get("completion_tokens") or 0 for r in rows])), 1)}

    S["per_arm"] = {a: {m: boot_ci([(float(r[m]) if r.get(m) is not None else None)
                                    for r in rows if r["arm"] == a]) for m in METRICS}
                    for a in ARMS}
    S["tests"] = {m: tests(paired(rows, m)) for m in METRICS}
    S["selective_prediction"] = selective(rows)
    S["similarity"] = similarity(rows)

    classes = sorted({r["pred_cls_name"] for r in rows})
    S["per_class"] = {}
    for c in classes:
        S["per_class"][c] = {
            "n_det": len({r["det_id"] for r in rows if r["pred_cls_name"] == c}),
            **{m: {a: boot_ci([(float(r[m]) if r.get(m) is not None else None) for r in rows
                               if r["arm"] == a and r["pred_cls_name"] == c])["mean"]
                   for a in ARMS} for m in METRICS},
            "tests": {m: tests(paired(rows, m, c)) for m in ["HR", "refused"]},
        }

    json.dump(S, open(args.out, "w"), indent=2)
    print(json.dumps({k: S[k] for k in ["rows", "parsed_ok", "served_models", "per_arm",
                                        "selective_prediction", "similarity"]}, indent=1))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())
