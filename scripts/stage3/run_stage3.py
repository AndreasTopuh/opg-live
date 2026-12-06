"""
Stage 3 orchestrator: for each detection × 3 arms -> RAG retrieve -> GPT-4o (OpenRouter)
-> parse L-F-V -> HR/GS/CTC metrics. Save results.jsonl to Drive.

RAG chunks are RETRIEVED ONCE per detection and reused across the 3 arms (held
constant, §4.3). Only the spatial referent (arm) changes.

Use --limit for a cheap test first (e.g. --limit 3 = 9 GPT-4o calls) before the full run.
"""
import argparse
import json
import os
import time

from llm_gpt import LAST_META, explain, get_client
from metrics import explanation_metrics, kb_by_id
from prompt_builder import build_prompt
from retriever import Retriever, aspect_queries

ARMS = ["bbox", "mask", "hybrid"]


def run(args):
    art_dir = f"{args.drive}/outputs/artifacts"
    manifest = [json.loads(l) for l in open(f"{art_dir}/manifest.jsonl")]
    if args.limit:
        manifest = manifest[: args.limit]
    print(f"Detections: {len(manifest)} × {len(ARMS)} arms = {len(manifest)*len(ARMS)} GPT-4o calls")

    retr = Retriever(args.kb)
    kb = kb_by_id(retr.chunks)
    client = get_client()

    out_path = args.out or f"{args.drive}/outputs/metrics/results.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = set()
    if args.resume and os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            done.add((r["det_id"], r["arm"]))
        print(f"Resume: {len(done)} (detection, arm) pairs already saved -> skipped")
    fout = open(out_path, "a" if args.resume else "w", encoding="utf-8")
    n_stop = 0

    n_done, n_fail = 0, 0
    for mi, m in enumerate(manifest):
        disease = m["pred_cls_name"]
        fdi = m.get("target_fdi")
        mask_id = m["det_id"]
        # RAG once per detection (identical for all 3 arms). Three aspects rather
        # than one string, so management and differential chunks are reachable.
        query = aspect_queries(disease)
        chunks = retr.search(query, k=args.k, disease=disease,
                             reserve_other=args.reserve_other)

        for arm in ARMS:
            if (m["det_id"], arm) in done:
                continue
            img = f"{art_dir}/{m['artifacts'][arm]}"
            prompt = build_prompt(arm, disease, fdi, chunks, mask_id,
                                  render=args.render,
                                  conf=None if args.no_conf_line else m.get("conf"),
                                  tau=args.tau, referent_wording=args.referent_wording)
            try:
                parsed, raw = explain(client, prompt, img, model=args.model, max_tokens=args.max_tokens)
            except Exception as e:
                print(f"  [{m['det_id']}|{arm}] API error: {e}")
                n_fail += 1
                # 402 = out of credit: every further call fails too. Stop instead of
                # hammering the API; re-run with --resume after topping up.
                if "402" in str(e):
                    n_stop += 1
                    if n_stop >= 3:
                        print("Stopping: out of credit (402). Top up, then re-run with --resume.")
                        fout.close()
                        return
                time.sleep(2)
                continue

            findings = (parsed or {}).get("findings", [])
            met = explanation_metrics(findings, kb, mask_id, target_fdi=fdi,
                                      hr_thr=args.hr_thr, disease=disease,
                                      version=args.metrics_version)
            fout.write(json.dumps({
                "det_id": m["det_id"],
                "arm": arm,
                "pred_cls": m["pred_cls"],
                "pred_cls_name": disease,
                "target_fdi": fdi,
                "correct_dx": m.get("correct"),
                "conf": m.get("conf"),
                "requires_review": (m.get("conf") is not None and m["conf"] < args.tau),
                "gt_diseases": m.get("gt_diseases"),
                "refused": any(str(f.get("field", "")).lower() == "insufficient_evidence"
                               for f in findings),
                "retrieved": [c["id"] for c in chunks],
                "parsed_ok": parsed is not None,
                "model": args.model,
                **LAST_META,
                **met,
                "raw": raw,
            }) + "\n")
            fout.flush()
            n_done += 1
        if (mi + 1) % 10 == 0:
            print(f"  {mi+1}/{len(manifest)} detections done")

    fout.close()
    print(f"\nOK: {n_done} results ({n_fail} failed) -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="/content/drive/MyDrive/opg-live")
    ap.add_argument("--kb", default="/content/opg-live/data/kb")
    ap.add_argument("--model", default="openai/gpt-4o")
    ap.add_argument("--k", type=int, default=5)            # top-k RAG chunks
    ap.add_argument("--reserve_other", type=int, default=1,
                    help="slots reserved for chunks OUTSIDE the predicted class "
                         "(general / mimic / scope), so the model is offered "
                         "material it could contradict")
    ap.add_argument("--hr_thr", type=float, default=0.35)  # lexical support threshold
    ap.add_argument("--limit", type=int, default=0)        # 0 = all
    ap.add_argument("--max_tokens", type=int, default=900)
    ap.add_argument("--no_conf_line", action="store_true",
                    help="ablation A1: leave the detector-confidence line out of the prompt")
    ap.add_argument("--referent_wording", choices=["lesion", "tooth"], default="lesion",
                    help="ablation A2: 'tooth' names the mask as the diseased tooth (crop render)")
    ap.add_argument("--resume", action="store_true",
                    help="append to --out and skip (detection, arm) pairs already saved")
    ap.add_argument("--out", default="",
                    help="results path (default <drive>/outputs/metrics/results.jsonl); "
                         "use a separate file per model / pilot so runs never overwrite")
    ap.add_argument("--render", choices=["crop", "overlay"], default="crop",
                    help="must match how make_artifacts.py rendered the artifacts, "
                         "otherwise the prompt describes the wrong referent")
    ap.add_argument("--metrics_version", type=int, default=3,
                    help="3 = refusal-aware HR + CIT; 2 = redesigned GS + class-aware CTC; "
                         "1 = June-pilot definitions")
    ap.add_argument("--tau", type=float, default=0.45,
                    help="detector confidence below this is flagged for human review in "
                         "the prompt, so the model hedges instead of explaining a "
                         "proposal it cannot see (error-propagation guard, layer 1)")
    run(ap.parse_args())
