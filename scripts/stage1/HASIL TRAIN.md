MODEL: YOLOV8m.PT

FIRST TRIAL:

konvert dentex to yolo:
{
    Images: 705 (disease 678 + background 27) | train 599 | val 106
    train boxes: {'Impacted': 507, 'Caries': 1847, 'Periapical Lesion': 135, 'Deep Caries': 487}
    val   boxes: {'Impacted': 97, 'Caries': 342, 'Periapical Lesion': 23, 'Deep Caries': 91}
    OK: 3529 boxes written. Dataset YAML: /content/yolo/dentex.yaml
    --- contoh label ---
    1 0.654290 0.461661 0.051738 0.245924
    1 0.274418 0.636433 0.070175 0.227964
}

parameter:
{
    epochs=80, imgsz=1024, batch=16,
}

time train yolov8m:

start: 2.55 PM

epoch 1
mAP50 - 0.283
mAP50-95 - 0.183

epoch 36
mAP50 - 49
mAP50-95 - 0.332

end : 3.15

Model summary (fused): 93 layers, 25,842,076 parameters, 0 gradients, 78.7 GFLOPs
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 4/4 2.7it/s 1.5s0.6s
                   all        106        552      0.577      0.544       0.54      0.366
              Impacted         41         97      0.717      0.938      0.895       0.58
                Caries         92        341      0.465      0.554      0.506      0.363
     Periapical Lesion         17         23      0.523      0.348      0.349      0.251
           Deep Caries         48         91      0.605      0.336      0.409      0.269


============
## Stage 1 — YOLOv8m Disease Detector (baseline)

**Setup:** YOLOv8m, COCO-pretrained → fine-tuned di DENTEX disease split.
Stratified split train 599 / val 106 (seed 42, + 27 background images).
imgsz 1024, batch 16, AdamW (auto lr 0.00125), patience 20.
GPU: SageMaker A10G 24GB. Early-stop epoch 36, best epoch 16 (~15 menit).

**Hasil (eval `model.val`, best.pt):**

| Kelas | mAP50 | mAP50-95 |
|---    |---    |---    |
| **all** | **0.539** | **0.365** |
| Impacted | 0.894 | 0.574 |
| Caries | 0.507 | 0.366 |
| Deep Caries | 0.408 | 0.269 |
| Periapical Lesion | 0.346 | 0.249 |

**Catatan:** Periapical terendah (n=23 val) — konsisten dgn keterbatasan power H4.
Stage 1 = baseline (no arch mod / no loss reweighting), bukan kontribusi.
Bandingan DENTEX-2023 (He L., diagnosis): mAP50 0.543 — NOT apples-to-apples
(task hierarkis vs flat, hidden test vs split sendiri).

========



