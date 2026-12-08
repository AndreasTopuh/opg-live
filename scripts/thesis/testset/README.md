# Stages 1 and 2 on the official DENTEX test set

`TESTSET_RUN` is a folder with `data/test_data.zip` (Hugging Face, ibrahimhamamci/DENTEX). Results go to `$TESTSET_RUN/results`.

    pip install --no-deps --target $TESTSET_RUN/ultralytics_8.4.72 ultralytics==8.4.72   # version behind Table 5.1
    python convert_test.py          # raw label names -> the four classes, COCO and YOLO layout
    python eval_test.py check       # needs the stored GPU results; stop if they are not reproduced
    python eval_test.py stage1
    python eval_test.py stage2
    python analyze_test.py stage1ci && python analyze_test.py
    python sensitivity.py

`x86_resize.py`: OpenCV's ARM build rounds `cv2.resize` differently from the x86 build used for training and validation.
That moved detector scores by up to 0.04, so the x86 arithmetic is reproduced here.
