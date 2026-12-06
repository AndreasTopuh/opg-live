# OPG-Live

Panoramic dental radiograph (OPG) analysis pipeline for MSc in Artificial Intelligence thesis at Asia Pacific University (APU).

Author: Andreas Jeno Figo Topuh
Supervisor: Assoc. Prof. Dr. Sivakumar Vengusamy

## Overview

The pipeline runs in three stages on DENTEX panoramic radiographs:

1. **Stage 1 (Detection & Enumeration):** YOLOv8m detects four dental conditions (Impacted, Caries, Periapical Lesion, Deep Caries) and a second YOLOv8m model assigns 32 FDI tooth numbers.
2. **Stage 2 (Segmentation):** SAM ViT-H with a Medical SAM Adapter (8.16% trainable parameters) segments the detected diseased tooth. Because DENTEX polygons trace the full diseased tooth, Stage 2 performs class-conditioned tooth segmentation.
3. **Stage 3 (Grounded Explanation):** Retrieval-augmented explanation over a 27-entry dental knowledge base (BGE-M3 embeddings) with 3-arm visual grounding comparison (box crop, mask, hybrid).

## Validation Results

| Stage / Metric | Result |
|---|---|
| Stage 1 disease detector | mAP50 0.539, mAP50-95 0.365 |
| Stage 1b tooth enumeration | mAP50 0.940, FDI assignment 91.8% |
| Stage 2 adapter vs zero-shot SAM (GT box) | Dice 0.942 vs 0.780, HD95 4.39 vs 14.23 px |
| Stage 2 with YOLO boxes / end-to-end | Dice 0.917 on detected teeth, 0.605 overall |
| Latency Stages 1-2 (A10G GPU) | 0.64 s per OPG |
| Stage 3 evaluation | 405 explanations + ablation (reported in thesis Ch. 5.4) |

## Repository Structure

| Path | Description |
|---|---|
| `backend/` | FastAPI application and web demo interface (`backend/static/index.html`) |
| `data/` | Knowledge base chunks (`data/kb/chunks.jsonl`). DENTEX dataset files are excluded from Git. |
| `frontend/` | Earlier React UI prototype |
| `notebooks/sagemaker/` | AWS SageMaker notebooks for environment setup and training |
| `scripts/` | Pipeline scripts for Stage 1–3, RAG evaluation, and thesis benchmarks |
| `requirements.txt` | Python package dependencies |

## Environment & Weights

- Trained model checkpoints are stored locally in `checkpoints/` (git-ignored).
- API keys for Stage 3 explanations are read from `.env` (git-ignored), e.g. `ANTHROPIC_API_KEY=...`.
- Install Python dependencies with:

```bash
pip install -r requirements.txt
```
