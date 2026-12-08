"""Exploratory checks on the final experiment. NOT part of PLAN.md; reported as exploratory.
  python explore_final.py --run <dir>   -> <run>/exploratory.json"""
import argparse, json
from collections import defaultdict
import numpy as np
from analyze_final import ARMS, CLASSES, arm_tests, auc, boot_mean, jl, r4
from metrics import hallucination_rate_v3, kb_by_id


def run(a):
    rows = jl(f"{a.run}/results/main.jsonl"); kb = kb_by_id(json.load(open(f"{a.run}/kb/kb_meta.json")))
    man = {m["det_id"]: m for m in jl(f"{a.run}/artifacts/manifest.jsonl")}; out = {}

    def hr_variant(name, keep):
        d, per, n_claims = defaultdict(dict), {x: [] for x in ARMS}, {x: 0 for x in ARMS}
        for r in rows:
            if r["refused"]:
                continue
            f = [x for x in r["parsed"]["findings"] if keep(x)]
            hr, _, n = hallucination_rate_v3(f, kb)
            if hr is not None:
                per[r["arm"]].append(hr); d[r["det_id"]][r["arm"]] = hr; n_claims[r["arm"]] += n
        M = np.array([[v[x] for x in ARMS] for v in d.values() if len(v) == 3])
        out[name] = {"per_arm": {x: boot_mean(v) for x, v in per.items()}, "claims": n_claims, "tests": arm_tests(M)}

    hr_variant("HR_findings_on_target_tooth", lambda f: f["field"] == "finding" and f["mask_id"] is not None)
    hr_variant("HR_findings_elsewhere", lambda f: f["field"] == "finding" and f["mask_id"] is None)
    hr_variant("HR_recommendations", lambda f: f["field"] == "recommendation")
    ex = [r for r in rows if not r["refused"]]
    out["findings_per_explanation"] = {x: {"on_tooth": r4(np.mean([sum(f["field"] == "finding" and f["mask_id"] is not None for f in r["parsed"]["findings"]) for r in ex if r["arm"] == x])),
                                           "elsewhere": r4(np.mean([sum(f["field"] == "finding" and f["mask_id"] is None for f in r["parsed"]["findings"]) for r in ex if r["arm"] == x]))} for x in ARMS}
    out["auc_by_class"] = {c: {**{x: r4(auc([r["probability"] for r in rows if r["arm"] == x and r["pred_cls_name"] == c], [r["correct_dx"] for r in rows if r["arm"] == x and r["pred_cls_name"] == c])) for x in ARMS},
                               "detector": r4(auc([m["conf"] for m in man.values() if m["pred_cls_name"] == c], [m["correct"] for m in man.values() if m["pred_cls_name"] == c]))} for c in CLASSES}
    kind = lambda m: "correct" if m["correct"] else "wrong class" if m["matched_gt_cls"] is not None else "no diseased tooth"
    out["refused_by_kind"] = {x: {k: [sum(r["refused"] for r in rows if r["arm"] == x and kind(man[r["det_id"]]) == k), sum(1 for r in rows if r["arm"] == x and kind(man[r["det_id"]]) == k)]
                                  for k in ("correct", "wrong class", "no diseased tooth")} for x in ARMS}
    out["ctc_parts"] = {x: {k: r4(np.mean([r[k] for r in rows if r["arm"] == x])) for k in ("ctc_wrong_fdi", "ctc_adjacency")} for x in ARMS}
    out["ctc_by_class"] = {c: {x: r4(np.mean([r["CTC"] for r in rows if r["arm"] == x and r["pred_cls_name"] == c])) for x in ARMS} for c in CLASSES}
    # ablation: below and above tau, is the extra refusal selective?
    from scipy.stats import fisher_exact
    score = jl(f"{a.run}/results/score.jsonl"); by = {c: {(r["det_id"], r["arm"]): r for r in rs} for c, rs in (("main", rows), ("score", score))}
    out["refused_by_side_of_tau"] = {}
    for x in ("bbox", "mask"):
        for side, sel in (("below", lambda m: m["conf"] < 0.45), ("above", lambda m: m["conf"] >= 0.45)):
            for c in ("main", "score"):
                k = {ok: [sum(by[c][d, x]["refused"] for d, m in man.items() if sel(m) and m["correct"] == ok), sum(1 for m in man.values() if sel(m) and m["correct"] == ok)] for ok in (True, False)}
                out["refused_by_side_of_tau"][f"{x} {side} {c}"] = {"correct": k[True], "wrong": k[False], "fisher_p": float(f"{fisher_exact([[k[False][0], k[False][1] - k[False][0]], [k[True][0], k[True][1] - k[True][0]]])[1]:.3g}")}
    mention = lambda r: any(w in json.dumps(r["parsed"]["findings"]).lower() for w in ("score", "threshold", "0.45"))
    out["replies_that_mention_the_score"] = {f"{c} {x}": [sum(mention(by[c][d, x]) for d in man), len(man)] for c in by for x in ("bbox", "mask")}
    import re
    hidden = re.compile(r"mask(ed|ing)|black(ed)?[ -]?out|painted|outside the (tooth |visible )?outline|excluded from|cropped out|(not|cannot|can't)( be)? (visible|shown|seen|judged|assessed|classified|determined|evaluated|measured|graded)", re.I)
    imp = [r for r in rows if r["pred_cls_name"] == "Impacted"]
    out["impaction_replies_saying_surroundings_hidden"] = {x: [sum(bool(hidden.search(" ".join(f["value"] for f in r["parsed"]["findings"] if f["field"] == "finding"))) for r in imp if r["arm"] == x), sum(r["arm"] == x for r in imp)] for x in ARMS}
    out["impaction_prompts_with_impacted_03"] = [sum("impacted_03" in r["retrieved"] for r in imp if r["arm"] == "bbox"), len(imp) // 3]
    out["ctc_without_impacted"] = {x: boot_mean([r["CTC"] for r in rows if r["arm"] == x and r["pred_cls_name"] != "Impacted"]) for x in ARMS}
    out["ctc_without_impacted_tests"] = arm_tests(np.array([[next(r["CTC"] for r in rows if r["det_id"] == d and r["arm"] == x) for x in ARMS] for d, m in man.items() if m["pred_cls_name"] != "Impacted"], float))
    json.dump(out, open(f"{a.run}/exploratory.json", "w"), indent=1); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    for k, v in run(ap.parse_args()).items():
        print(k, json.dumps(v))
