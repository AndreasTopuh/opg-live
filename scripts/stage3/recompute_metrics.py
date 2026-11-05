"""
Recompute HR/GS/CTC from saved 'raw' LLM responses. NO API calls -> FREE.
Use this to change metric definitions/thresholds without re-spending on the API.
Only prompt/model changes require a paid re-run.

  python recompute_metrics.py --kb <kb_dir> --inp results.jsonl [--out new.jsonl] [--version 3]
"""
import argparse
import json

from llm_gpt import _parse_json
from metrics import explanation_metrics, kb_by_id


def run(args):
    kb = kb_by_id(json.load(open(f"{args.kb}/kb_meta.json", encoding="utf-8")))
    inp = args.inp or f"{args.drive}/outputs/metrics/results.jsonl"
    rows = [json.loads(l) for l in open(inp, encoding="utf-8")]

    out = []
    for r in rows:
        findings = (_parse_json(r.get("raw")) or {}).get("findings", [])
        met = explanation_metrics(
            findings, kb, r["det_id"],
            target_fdi=r.get("target_fdi"),
            hr_thr=args.hr_thr,
            disease=r["pred_cls_name"],
            version=args.version,
        )
        out.append({**r, **met, "metrics_version": args.version, "hr_thr": args.hr_thr})

    path = args.out or inp
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"Recomputed {len(out)} rows (metrics v{args.version}, thr {args.hr_thr}) -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="/content/drive/MyDrive/opg-live")
    ap.add_argument("--kb", default="/content/opg-live/data/kb")
    ap.add_argument("--inp", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--version", type=int, default=3)
    ap.add_argument("--hr_thr", type=float, default=0.35)
    run(ap.parse_args())
