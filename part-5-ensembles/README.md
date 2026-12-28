# Part 5: Model ensembles

Back to the [main README](../README.md).

## What this part covers

Running several models as one pipeline inside Triton, so the client sends one request and gets the final text back. In Part 1 the client made two network calls and did the cropping and decoding itself. Here those steps move to the server.

| Step | Model | Type | What it does |
|---|---|---|---|
| 1 | `detection_preprocessing` | Python | Reads the image bytes and prepares the image |
| 2 | `text_detection` | ONNX | Finds where the text is |
| 3 | `detection_postprocessing` | Python | Crops each text region |
| 4 | `text_recognition` | ONNX | Reads each cropped region |
| 5 | `recognition_postprocessing` | Python | Turns the output into text |

`ensemble_model` is only a config file that connects these five models.

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one shared NVIDIA RTX A4000 |
| Triton | Release 24.08 (server and SDK containers) |
| Guide | [Part 5: Model ensembles](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_5-Model_Ensembles) |

## Steps

**1. Reuse my ONNX models**

The guide's export scripts rebuild the same two models from Part 1, and both configs use the same tensor names as mine (`input.1` and `308` for the recognizer). I copied my detection model and my dynamic recognizer from Parts 1 and 2.

```bash
mkdir -p model_repository/text_detection/1 model_repository/text_recognition/1
cp ../Part_1-model_deployment/detection.onnx model_repository/text_detection/1/model.onnx
cp ../Part_1-model_deployment/str_dynamic.onnx model_repository/text_recognition/1/model.onnx
```

**2. Start Triton with the dependencies**

The Python models need two extra packages, so I started the server container interactively and installed them first.

```bash
sudo docker run --gpus=1 -it --shm-size=1G --rm --net=host -v ${PWD}:/workspace/ -v ${PWD}/model_repository:/models nvcr.io/nvidia/tritonserver:24.08-py3
pip install torchvision opencv-python-headless
tritonserver --model-repository=/models
```

All six models reach `READY`:

![All six models READY](images/models-ready.png)

**3. Run the client**

```bash
sudo docker run -it --rm --net=host -v ${PWD}:/workspace/ nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
python3 client.py
```

## Problem and fix

The first run failed: `detection_preprocessing` raised `UnidentifiedImageError`.

![First run error](images/first-run-error.png)

The image was a valid JPEG (the same one as Part 1). The install step had upgraded numpy to 2.2, which I think broke how the Python model reads the bytes (my guess; the fix worked). pip also warned that OpenCV 5.1 needs numpy 2, so I pinned both inside the server container and restarted Triton:

```bash
pip install "numpy<2"
pip install "opencv-python-headless==4.9.0.80"
tritonserver --model-repository=/models
```

## Result

One request with the full image returned text, with detection, cropping, recognition and decoding all running inside the server in a single network call.

![Client output](images/client-output.png)

## What I saw

- The text is not clean. The result is a list of short fragments, and the big word STOP does not appear as a word, while Part 1 read "stop" from the same image. I did not check each fragment against the photo.
- A likely cause, not confirmed: the ensemble's preprocessing cuts a centered square from the photo, while the Part 1 client resized the whole image. The guide shows no expected output, so I cannot compare.
- Setup details: install the two Python packages in the server container, and keep numpy below version 2 for this Triton version.
- Ensembles fit a fixed chain of steps. Part 6 covers pipelines with conditions or loops.
