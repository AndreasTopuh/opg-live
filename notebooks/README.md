# Notebooks

All training and setup notebooks in this repository target AWS SageMaker (`ml.g5.xlarge`, NVIDIA A10G 24 GB).

## Contents

- `sagemaker/00_setup_sagemaker.ipynb`: EBS paths (`~/SageMaker/opg-data/`), dependency setup, SAM ViT-H download, DENTEX verification, and Stage 2 Medical SAM Adapter training (`--epochs 8 --bs 1 --accum 8 --lr 1e-4`).
- `sagemaker/stage1/03_stage1_yolo_sagemaker.ipynb`: Stage 1 YOLOv8m disease detector training and validation.
- `sagemaker/stage2/_TODO.md` and `sagemaker/stage3/_TODO.md`: Notes on Stage 2 and Stage 3 execution.

## Notes

- Persistent files on SageMaker live under `~/SageMaker/opg-data/`. Python packages need to be reinstalled after each instance Stop/Start.
- Final checkpoint weights used for the thesis are the SageMaker runs (Stage 2 adapter best epoch 4, Dice 0.9416; Stage 1 disease YOLOv8m).
