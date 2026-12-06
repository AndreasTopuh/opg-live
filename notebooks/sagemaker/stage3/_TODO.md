# Stage 3 on SageMaker

Only the artefact rendering needs a GPU: `scripts/stage3/make_artifacts.py` (YOLO + SAM) was run here.
The explanation runs (Claude Sonnet 5.5, 405 calls + ablation) ran on a laptop with
`scripts/stage3/run_stage3.py` — they are API calls and need no GPU.
