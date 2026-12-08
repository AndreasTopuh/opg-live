# scripts/ — all pipeline logic

Plain Python, version-controlled. Notebooks only call these. Every script takes `--drive <root>`
(Colab `/content/drive/MyDrive/opg-live`, SageMaker `~/SageMaker/opg-data`, laptop any folder).
Scripts that import across stages add `stage1/2/3` to `sys.path` themselves.

## stage1/ — detection
| Script | What | Runs on |
|---|---|---|
| `dentex_to_yolo.py` | DENTEX disease COCO → YOLO format, stratified **per-image** split (seed 42), clears its output folder first | any |
| `dentex_to_yolo_enum.py` | DENTEX enumeration → YOLO, 32 FDI classes | any |
| `fdi_assign.py` | tooth detector wrapper + FDI assignment by box containment | GPU/CPU |

## stage2/ — segmentation
| Script | What | Runs on |
|---|---|---|
| `dentex_dataset.py` | disease polygons → (image, box prompt, mask, class); per-image split, `--val_images` reuses the Stage-1 split | any |
| `sam_adapter.py` | Medical SAM Adapter (Wu et al., 2025): 2 adapters per ViT-H block, frozen encoder; `trainable_report()` → 8.16% | GPU |
| `train_adapter.py` | Dice + BCE, AdamW 1e-4, fp16, grad accumulation; prints split overlap check | GPU |
| `eval_segmentation.py` | Dice / IoU / HD95 per class, adapter or zero-shot (`--adapter ""`) | GPU |

## stage3/ — explanation experiment
| Script | What |
|---|---|
| `make_artifacts.py` | YOLO → SAM+adapter → 3 arm images (crop, 25% margin) + `manifest.jsonl`; GPU |
| `fix_manifest_gt.py` | re-score a manifest against every disease on the matched tooth (no GPU) |
| `make_overview.py` | whole-OPG overview rendering + class colours (used by the demo backend) |
| `embed_kb.py` | BGE-M3 embeddings of `data/kb/chunks.jsonl` → `kb_embeddings.npy` + `kb_meta.json` |
| `retriever.py` | NumPy cosine search; `aspect_queries()` = the 3 queries shared by experiment and demo |
| `prompt_builder.py` | 3-arm prompt + L-F-V schema; flags for the ablation (`referent_wording`) |
| `llm_gpt.py` | model client: Anthropic API directly when `ANTHROPIC_API_KEY` is set, else OpenRouter; `DEFAULT_MODEL` = Claude Sonnet 5.5; stores provenance per call |
| `final_run.py` | **final thesis experiment** (Dec 2026): renders the arms (black mask, 1024 px), sends 135 × 3 requests to Claude Opus 5.5 through the Message Batches API, scores them; `--condition score` is the ablation |
| `analyze_final.py` | **analysis of the final experiment**, fixed in the run's `PLAN.md` before the run and unchanged since; its `summary.json` holds the planned Stage-3 results of the thesis, except text similarity (next row) |
| `similarity_corrected.py` | **text similarity reported in the thesis**; written after the run, because `analyze_final.py` uses the `difflib` default (`autojunk=True`), which skips common characters in long texts and gives values that are too low (0.105 instead of 0.424); also compares two replies to the same image |
| `explore_final.py` | checks added after the plan, reported as such in the thesis |
| `run_stage3.py` | development runs only: detections × 3 arms → retrieve → model → metrics → JSONL; `--resume`, `--max_tokens`, ablation flags `--no_conf_line --referent_wording tooth` |
| `metrics.py` | HR / GS / CTC (v1 June pilot, v2, **v3 used in the thesis**: refusal-aware HR, citation validity) |
| `recompute_metrics.py` | re-score saved responses with any metric version / threshold — no API calls |
| `analyze_run.py` | development runs only: per-arm bootstrap CIs, Friedman + Wilcoxon (Bonferroni), selective prediction, cross-arm similarity (also with the `difflib` default), per class |
| `analyze_supplement.py` | HR threshold sensitivity, claims-only CTC, refusal by class × arm × correctness |

## thesis/ — measurements for the report
| Script | What |
|---|---|
| `measure_latency.py` | per-stage latency on one GPU (thesis Table 5.11) |
| `testset/` | Stages 1 and 2 on the official DENTEX test set (250 radiographs), see its README |
| `make_qualitative.py` | random example masks per class: GT / zero-shot / adapter (Figure 5.3) |
| `eval_end_to_end.py` | segmentation prompted by YOLO boxes vs GT boxes (Table 5.4) |

## Typical order
```
stage1: dentex_to_yolo → train YOLO (notebook) → dentex_to_yolo_enum → train enum YOLO
stage2: train_adapter --val_images <stage1 val> → eval_segmentation (adapter and zero-shot)
stage3: make_artifacts → fix_manifest_gt → embed_kb → final_run prepare → final_run submit/collect → analyze_final → similarity_corrected → explore_final
thesis: measure_latency · make_qualitative · eval_end_to_end
```
