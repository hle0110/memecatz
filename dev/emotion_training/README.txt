How assets/emotion_model_quantized.tflite was made (web/ has the same file).

Put train.parquet, public.parquet and private.parquet (FER2013, for example
Aaryan333/fer2013_train_publicTest_privateTest on Hugging Face) in a folder
outside the repository and point EMOTION_DATA at it. Never commit the photos.

1. python prep.py          the desktop requirements, pyarrow
2. python train.py         torch, numpy; about 20 minutes on an M5 Pro
3. python export.py final  tensorflow, keras

Then copy final_dynamic.tflite over both model files and run
dev/emotion_accuracy.py on private.parquet, which training never sees, plus
all the tests and dev/browser_smoke.py: the browser can refuse a file that
the desktop accepts.
