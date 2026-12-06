# Stage 2 on SageMaker

No separate notebook. The final adapter was trained from a cell in `../00_setup_sagemaker.ipynb`:
`train_adapter.py --drive ~/SageMaker/opg-data --val_images ~/SageMaker/yolo/images/val --epochs 8 --bs 1 --accum 8 --lr 1e-4`
(8 epochs, best epoch 4, Dice 0.9416, ~35 min/epoch on the A10G).
Evaluation: `scripts/stage2/eval_segmentation.py` and `scripts/thesis/eval_end_to_end.py`.
