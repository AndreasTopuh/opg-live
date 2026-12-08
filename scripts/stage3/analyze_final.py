"""
Analysis of the final Stage-3 experiment, exactly as fixed in <run>/PLAN.md.
Every Stage-3 number in the thesis is read from the JSON this script writes.

  python analyze_final.py --run <dir>            -> <run>/summary.json
"""
import argparse
import difflib
import itertools
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest, fisher_exact, friedmanchisquare, wilcoxon

from metrics import hallucination_rate_v3, kb_by_id

ARMS = ["bbox", "mask", "hybrid"]
PAIRS = [("bbox", "mask"), ("bbox", "hybrid"), ("mask", "hybrid")]
CLASSES = ["Caries", "Deep Caries", "Periapical Lesion", "Impacted"]
TAU = 0.45
B = 10_000


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def r4(x):
    return None if x is None or np.isnan(x) else round(float(x), 4)


def pfmt(p):
    return float(f"{p:.3g}")


def boot_mean(v, seed=0):
    v = np.array([float(x) for x in v if x is not None])
    if len(v) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    idx = np.random.default_rng(seed).integers(0, len(v), size=(B, len(v)))
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return {"mean": r4(v.mean()), "lo": r4(lo), "hi": r4(hi), "n": len(v)}


def grid(rows, key, keep=lambda r: True):
    """detections x arms array of `key`, only detections with a value in all arms."""
    d = defaultdict(dict)
    for r in rows:
        if keep(r) and r.get(key) is not None:
            d[r["det_id"]][r["arm"]] = float(r[key])
    return np.array([[v[a] for a in ARMS] for v in d.values() if len(v) == 3]).reshape(-1, 3)


def arm_tests(M):
    out = {"n_paired": len(M)}
    if len(M) < 3 or np.allclose(M, M[:, :1]):
        return {**out, "note": "too few pairs or no difference"}
    s, p = friedmanchisquare(*M.T)
    out["friedman"] = {"chi2": round(float(s), 2), "p": pfmt(p)}
    for x, y in PAIRS:
        a, b = M[:, ARMS.index(x)], M[:, ARMS.index(y)]
        if np.allclose(a, b):
            out[f"{x}_vs_{y}"] = {"note": "no difference"}
            continue
        w, p = wilcoxon(a, b)
        out[f"{x}_vs_{y}"] = {"p": pfmt(p), "p_bonf": pfmt(min(1, 3 * p))}
    return out


def mcnemar(rows, x, y, keep):
    """Exact McNemar on refusal: b = refused in x only, c = refused in y only."""
    d = defaultdict(dict)
    for r in rows:
        if keep(r):
            d[r["det_id"]][r["arm"]] = r["refused"]
    v = [k for k in d.values() if x in k and y in k]
    b = sum(k[x] and not k[y] for k in v)
    c = sum(k[y] and not k[x] for k in v)
    return {"n": len(v), f"refused_{x}": sum(k[x] for k in v), f"refused_{y}": sum(k[y] for k in v),
            f"only_{x}": b, f"only_{y}": c,
            "p": pfmt(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}


def hr_pair(rows, x, y, cls):
    d = defaultdict(dict)
    for r in rows:
        if r["pred_cls_name"] == cls and r["HR"] is not None:
            d[r["det_id"]][r["arm"]] = r["HR"]
    v = np.array([[k[x], k[y]] for k in d.values() if x in k and y in k]).reshape(-1, 2)
    out = {"n": len(v)}
    if len(v):
        out[f"HR_{x}"], out[f"HR_{y}"] = r4(v[:, 0].mean()), r4(v[:, 1].mean())
        out["p"] = 1.0 if np.allclose(v[:, 0], v[:, 1]) else pfmt(wilcoxon(v[:, 0], v[:, 1]).pvalue)
    return out


def beats(rows, win, lose, cls):
    """Plan rule for 'win beats lose' in one class."""
    i = mcnemar(rows, win, lose, lambda r: r["pred_cls_name"] == cls and r["correct_dx"])
    ii = hr_pair(rows, win, lose, cls)
    disc = i[f"only_{win}"] + i[f"only_{lose}"]
    votes = []
    if i["p"] < 0.05:
        votes.append(1 if i[f"refused_{win}"] < i[f"refused_{lose}"] else -1)
    if ii["n"] and ii["p"] < 0.05:
        votes.append(1 if ii[f"HR_{win}"] < ii[f"HR_{lose}"] else -1)
    if disc < 6 and ii["n"] < 6:
        res = "not testable"
    elif 1 in votes and -1 not in votes:
        res = "supported"
    else:
        res = "not supported"
    return {"refusal_of_correct": i, "hr_of_explanations": ii, "outcome": res}


def auc(score, label):
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or not y.any():
        return np.nan
    d = s[y][:, None] - s[~y][None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def cluster_boot(groups, fn, seed=0):
    """Bootstrap over radiographs. groups: list of index arrays; fn(idx) -> float."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(B):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        out.append(fn(idx))
    return [r4(x) for x in np.nanpercentile(out, [2.5, 97.5])]


def discrimination(rows, man, arms=ARMS):
    ids = [m["det_id"] for m in man]
    y = np.array([m["correct"] for m in man])
    conf = np.array([m["conf"] for m in man])
    img = np.array([m["img_file"] for m in man])
    groups = [np.where(img == g)[0] for g in sorted(set(img))]
    out = {"detector_score": {"auc": r4(auc(conf, y)),
                              "auc_ci": cluster_boot(groups, lambda i: auc(conf[i], y[i])),
                              "tau": {"kept": int((conf >= TAU).sum()),
                                      "coverage": r4((conf >= TAU).mean()),
                                      "precision": r4(y[conf >= TAU].mean())}},
           "all": {"kept": len(y), "precision": r4(y.mean())}}
    by = {(r["det_id"], r["arm"]): r for r in rows}

    def prec_gap(i, kept):
        k = int(kept[i].sum())
        if k == 0:
            return np.nan
        top = np.argsort(-conf[i], kind="stable")[:k]
        return y[i][kept[i]].mean() - y[i][top].mean()

    for a in arms:
        kept = np.array([not by[d, a]["refused"] for d in ids])
        prob = np.array([by[d, a]["probability"] for d in ids], float)
        rc, rw = int((~kept & y).sum()), int((~kept & ~y).sum())
        nc, nw = int(y.sum()), int((~y).sum())
        p = fisher_exact([[rw, nw - rw], [rc, nc - rc]])[1]
        k = int(kept.sum())
        top = np.argsort(-conf, kind="stable")[:k]
        both = kept & (conf >= TAU)
        out[a] = {
            "refused_correct": [rc, nc], "refused_wrong": [rw, nw],
            "fisher_p": pfmt(p), "fisher_p_bonf": pfmt(min(1, 3 * p)),
            "kept": k, "coverage": r4(k / len(y)), "precision": r4(y[kept].mean()) if k else None,
            "score_only_same_coverage": r4(y[top].mean()) if k else None,
            "precision_gap_ci": cluster_boot(groups, lambda i: prec_gap(i, kept)),
            "kept_and_above_tau": {"kept": int(both.sum()),
                                   "precision": r4(y[both].mean()) if both.any() else None},
            "auc": r4(auc(prob, y)), "auc_ci": cluster_boot(groups, lambda i: auc(prob[i], y[i])),
            "auc_minus_detector": r4(auc(prob, y) - auc(conf, y)),
            "auc_minus_detector_ci": cluster_boot(
                groups, lambda i: auc(prob[i], y[i]) - auc(conf[i], y[i])),
            "mean_probability": {"correct": r4(prob[y].mean()), "wrong": r4(prob[~y].mean())}}
    n = {c: [sum(r["refused"] for r in rows if r["correct_dx"] == c),
             sum(r["correct_dx"] == c for r in rows)] for c in (True, False)}
    out["pooled_descriptive"] = {"refused_correct": n[True], "refused_wrong": n[False]}
    return out


def text(r):
    return " ".join(f["value"] for f in r["parsed"]["findings"])


def similarity(rows):
    d = defaultdict(dict)
    for r in rows:
        d[r["det_id"]][r["arm"]] = r
    out = {}
    for name, keep in (("all", lambda a, b: True),
                       ("both_explained", lambda a, b: not a["refused"] and not b["refused"])):
        res, every = {}, []
        for x, y in PAIRS:
            s = [difflib.SequenceMatcher(None, text(v[x]), text(v[y])).ratio()
                 for v in d.values() if x in v and y in v and keep(v[x], v[y])]
            res[f"{x}_{y}"] = {"mean": r4(np.mean(s)) if s else None, "n": len(s)}
            every += s
        res["overall"] = r4(np.mean(every)) if every else None
        out[name] = res
    return out


def one_condition(rows, man, kb):
    S = {"replies": len(rows), "usable": sum(r["parsed_ok"] for r in rows),
         "models": sorted({r["served_model"] for r in rows if r.get("served_model")}),
         "tokens_in_mean": round(np.mean([r["prompt_tokens"] for r in rows]), 1),
         "tokens_out_mean": round(np.mean([r["completion_tokens"] for r in rows]), 1),
         "tokens_in_total": int(sum(r["prompt_tokens"] for r in rows)),
         "tokens_out_total": int(sum(r["completion_tokens"] for r in rows))}
    rows = [r for r in rows if r["parsed_ok"]]
    S["per_arm"] = {a: {**{m: boot_mean([r[m] for r in rows if r["arm"] == a])
                           for m in ("refused", "HR", "CIT", "GS", "CTC")},
                        "CTC_explained": boot_mean([r["CTC"] for r in rows
                                                    if r["arm"] == a and not r["refused"]]),
                        "verdicts": Counter(r["verdict"] for r in rows if r["arm"] == a)}
                    for a in ARMS}
    S["tests"] = {m: arm_tests(grid(rows, m)) for m in ("refused", "HR", "CIT", "GS", "CTC")}
    pat = defaultdict(dict)
    for r in rows:
        pat[r["det_id"]][r["arm"]] = "R" if r["refused"] else "E"
    S["pattern_box_mask_hybrid"] = Counter("".join(v[a] for a in ARMS) for v in pat.values() if len(v) == 3)
    S["discrimination"] = discrimination(rows, man)
    S["similarity"] = similarity(rows)
    S["hr_by_threshold"] = {
        str(t): {a: r4(np.mean([hallucination_rate_v3(r["parsed"]["findings"], kb, t)[0] for r in rows
                                if r["arm"] == a and not r["refused"]])) for a in ARMS}
        for t in (0.25, 0.35, 0.45)}
    S["per_class"] = {
        c: {"n": len({r["det_id"] for r in rows if r["pred_cls_name"] == c}),
            "refused": {f"{a}_{'correct' if ok else 'wrong'}": [
                sum(r["refused"] for r in rows if r["pred_cls_name"] == c and r["arm"] == a and r["correct_dx"] == ok),
                sum(1 for r in rows if r["pred_cls_name"] == c and r["arm"] == a and r["correct_dx"] == ok)]
                for a in ARMS for ok in (True, False)},
            "cannot_assess": {a: sum(r["verdict"] == "cannot_assess" for r in rows
                                     if r["pred_cls_name"] == c and r["arm"] == a) for a in ARMS},
            "HR": {a: boot_mean([r["HR"] for r in rows if r["pred_cls_name"] == c and r["arm"] == a]) for a in ARMS},
            "GS": {a: boot_mean([r["GS"] for r in rows if r["pred_cls_name"] == c and r["arm"] == a]) for a in ARMS},
            "refusal_tests": arm_tests(grid(rows, "refused", lambda r, c=c: r["pred_cls_name"] == c))}
        for c in CLASSES}

    # hypotheses
    H = {"H2": beats(rows, "mask", "bbox", "Caries"), "H3": beats(rows, "bbox", "mask", "Impacted"),
         "H4": beats(rows, "mask", "bbox", "Periapical Lesion")}
    h5 = {v: beats(rows, "hybrid", v, "Deep Caries") for v in ("bbox", "mask")}
    o5 = [v["outcome"] for v in h5.values()]
    h5["outcome"] = ("supported" if o5 == ["supported"] * 2 else
                     "not testable" if "not testable" in o5 and "not supported" not in o5 else "not supported")
    H["H5"] = h5
    worse = []
    for m, higher_is_worse in (("HR", True), ("CIT", False), ("GS", False), ("CTC", True)):
        M, T = grid(rows, m), S["tests"][m]
        for x in ("bbox", "mask"):
            t = T.get(f"{x}_vs_hybrid", {})
            if t.get("p_bonf", 1) < 0.05:
                diff = M[:, 2].mean() - M[:, ARMS.index(x)].mean()
                if (diff > 0) == higher_is_worse:
                    worse.append(f"{m} vs {x}")
    ref = {x: mcnemar(rows, "hybrid", x, lambda r: r["correct_dx"]) for x in ("bbox", "mask")}
    worse_ref = [x for x, t in ref.items() if t["p"] * 2 < 0.05 and t["refused_hybrid"] > t[f"refused_{x}"]]
    H["H1"] = {"worse_on_faithfulness": worse, "worse_on_refusal_of_correct": worse_ref,
               "refusal_of_correct": ref,
               "outcome": "not supported" if worse else "partly supported" if worse_ref else "supported"}
    S["hypotheses"] = H
    return S


def ablation(main, score, man):
    """Change in the model's probability when the detector score is added."""
    p = {c: {(r["det_id"], r["arm"]): r for r in rows if r["parsed_ok"]}
         for c, rows in (("main", main), ("score", score))}
    arms = [a for a in ARMS if any(k[1] == a for k in p["score"])]
    out = {"arms": arms}
    for name, sel in (("below_tau", lambda m: m["conf"] < TAU), ("at_or_above_tau", lambda m: m["conf"] >= TAU)):
        dets = [m["det_id"] for m in man if sel(m)
                and all((m["det_id"], a) in p[c] for a in arms for c in p)]
        avg = {c: np.array([np.mean([p[c][d, a]["probability"] for a in arms]) for d in dets]) for c in p}
        d = avg["score"] - avg["main"]
        w = wilcoxon(d).pvalue if not np.allclose(d, 0) else 1.0
        o = {"n": len(dets), "mean_probability": {c: r4(v.mean()) for c, v in avg.items()},
             "mean_change": boot_mean(d), "p": pfmt(w), "p_bonf": pfmt(min(1, 2 * w)), "refused": {}}
        for a in arms:
            b = sum(p["score"][x, a]["refused"] and not p["main"][x, a]["refused"] for x in dets)
            c = sum(p["main"][x, a]["refused"] and not p["score"][x, a]["refused"] for x in dets)
            o["refused"][a] = {"main": sum(p["main"][x, a]["refused"] for x in dets),
                               "score": sum(p["score"][x, a]["refused"] for x in dets),
                               "newly_refused": b, "no_longer_refused": c,
                               "p": pfmt(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0}
        out[name] = o
    return out


def run(a):
    man = jl(f"{a.run}/artifacts/manifest.jsonl")
    kb = kb_by_id(json.load(open(f"{a.run}/kb/kb_meta.json", encoding="utf-8")))
    main = jl(f"{a.run}/results/main.jsonl")
    S = {"main": one_condition(main, man, kb)}
    f = f"{a.run}/results/score.jsonl"
    if os.path.exists(f):
        score = jl(f)
        arms = [a for a in ARMS if any(r["arm"] == a for r in score)]
        S["score"] = {"replies": len(score), "usable": sum(r["parsed_ok"] for r in score), "arms": arms,
                      "tokens_in_total": int(sum(r["prompt_tokens"] for r in score)),
                      "tokens_out_total": int(sum(r["completion_tokens"] for r in score)),
                      "per_arm": {a: {"refused": boot_mean([r["refused"] for r in score if r["arm"] == a and r["parsed_ok"]]),
                                      "verdicts": Counter(r["verdict"] for r in score if r["arm"] == a and r["parsed_ok"])}
                                  for a in arms},
                      "discrimination": discrimination([r for r in score if r["parsed_ok"]], man, arms)}
        S["ablation"] = ablation(main, score, man)
    json.dump(S, open(f"{a.run}/summary.json", "w"), indent=1, ensure_ascii=False)
    print(f"-> {a.run}/summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run(ap.parse_args())
