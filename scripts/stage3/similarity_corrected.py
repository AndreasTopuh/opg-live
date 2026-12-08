"""Text similarity between the arms, as reported in the thesis (Sections 3.5.2.4 and 5.4.1). Written after the run.

analyze_final.py was fixed before the run and calls difflib.SequenceMatcher with its default autojunk=True. In a text of
200 characters or more this ignores every character that makes up more than 1% of the text, which is nearly every letter.
All compared texts are longer than that, so its values are far too low. autojunk=False gives the real ratio. No other
metric of the final experiment uses difflib.

Added for reference: the same measure for two replies to the SAME image (main run against the run with the score line,
which sent the box and mask images again with one extra prompt line). It shows what to expect when the image stays the same.

  python similarity_corrected.py --run <dir>   -> <run>/similarity_corrected.json"""
import argparse, json
from difflib import SequenceMatcher
import numpy as np
from analyze_final import PAIRS, jl, text


def run(a):
    man = jl(f"{a.run}/artifacts/manifest.jsonl"); ids = [m["det_id"] for m in man]
    M, S, P = ({(r["det_id"], r["arm"]): r for r in jl(f"{a.run}/results/{f}.jsonl")} for f in ("main", "score", "pilot"))
    images = sorted({m["img_file"] for m in man}); group = np.array([images.index(m["img_file"]) for m in man])

    def boot(x, seed=42, reps=10_000):
        """95% interval of a mean over detections, resampling radiographs."""
        s, n, rng = np.bincount(group, x), np.bincount(group), np.random.default_rng(seed)
        w = np.array([np.bincount(rng.integers(0, len(images), len(images)), minlength=len(images)) for _ in range(reps)])
        return [float(v) for v in np.percentile((w @ s) / (w @ n), [2.5, 97.5])]

    def values(autojunk):
        sim = lambda x, y: SequenceMatcher(None, text(x), text(y), autojunk=autojunk).ratio()
        cross = {f"{x}_{y}": np.array([sim(M[d, x], M[d, y]) for d in ids]) for x, y in PAIRS}
        both = {f"{x}_{y}": np.array([not M[d, x]["refused"] and not M[d, y]["refused"] for d in ids]) for x, y in PAIRS}
        same = {x: np.array([sim(M[d, x], S[d, x]) for d in ids]) for x in ("bbox", "mask")}
        sm, bm = (same["bbox"] + same["mask"]) / 2, cross["bbox_mask"]
        allp, allb = np.concatenate(list(cross.values())), np.concatenate([cross[k][both[k]] for k in cross])
        pilot = [sim(P[d, x], P[d, y]) for d in sorted({k[0] for k in P}) for x, y in PAIRS]
        rng = np.random.default_rng(42)
        other = np.mean([sim(M[ids[i], "bbox"], M[ids[j], "bbox"]) for i, j in (rng.choice(len(ids), 2, replace=False) for _ in range(500))])
        return {
            "different_image": {k: float(v.mean()) for k, v in cross.items()} | {"overall": float(allp.mean()), "highest_single_pair": float(allp.max()), "pairs_at_or_above_0.85": int((allp >= .85).sum()), "pairs": len(allp)},
            "different_image_both_explained": {k: float(cross[k][both[k]].mean()) for k in cross} | {"overall": float(allb.mean()), "n": {k: int(both[k].sum()) for k in cross}},
            "same_image": {k: float(v.mean()) for k, v in same.items()} | {"overall": float(sm.mean()), "highest_single_pair": float(max(v.max() for v in same.values()))},
            "same_image_minus_box_vs_mask": {"mean": float((sm - bm).mean()), "ci95": boot(sm - bm), "share_of_detections_above_zero": float((sm > bm).mean())},
            "different_tooth_same_arm_500_random_pairs": float(other),
            "pilot": {"overall": float(np.mean(pilot)), "pairs": len(pilot)},
        }

    n = [len(text(r)) for r in M.values()]
    out = {"text_length_characters": {"min": min(n), "median": float(np.median(n)), "max": max(n)},
           "full_match_autojunk_off": values(False), "library_default_autojunk_on": values(True)}
    json.dump(out, open(f"{a.run}/similarity_corrected.json", "w"), indent=1); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    print(json.dumps(run(ap.parse_args()), indent=1))
