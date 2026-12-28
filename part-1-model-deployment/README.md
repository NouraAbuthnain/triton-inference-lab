# Part 1: Model deployment

Back to the [main README](../README.md).

## What this part covers

How to serve more than one model with Triton. Two models work as one pipeline to read text in a photo: EAST finds where the text is, and a text recognizer reads it. The part also covers the model repository layout and the three model control modes.

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation with NVIDIA RTX A4000 GPUs |
| Triton | Release 24.08 (server 2.49.0), ONNX Runtime backend |
| Guide | [Part 1: Model deployment](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_1-model_deployment) |

## Steps

**1. Get the guide code**

```bash
git clone https://github.com/triton-inference-server/tutorials.git
```

**2. Convert the detector (EAST) to ONNX**

Download `frozen_east_text_detection.tar.gz` from the guide, unpack it, and convert it in a virtual environment. The GPU is hidden because tf2onnx failed to load the GPU libraries.

```bash
tar -xvf frozen_east_text_detection.tar.gz
python3 -m venv venv && source venv/bin/activate
pip install -U tf2onnx tensorflow
CUDA_VISIBLE_DEVICES="" python -m tf2onnx.convert --input frozen_east_text_detection.pb \
  --inputs "input_images:0" \
  --outputs "feature_fusion/Conv_7/Sigmoid:0","feature_fusion/concat_3:0" \
  --output detection.onnx
```

**3. Export the recognizer to ONNX**

Download the weights `None-ResNet-None-CTC.pth` and run the guide's export code inside the NVIDIA PyTorch container. It creates `str.onnx`.

```bash
sudo docker run -it --gpus all --shm-size=1g -v $(pwd):/workspace nvcr.io/nvidia/pytorch:24.08-py3
cd /workspace
python export_str.py
```

**4. Build the model repository**

Each model has a folder with a `config.pbtxt` (from the guide) and a numbered version folder that holds `model.onnx`.

```bash
mkdir -p model_repository/text_detection/1 model_repository/text_recognition/1
cp detection.onnx model_repository/text_detection/1/model.onnx
cp str.onnx model_repository/text_recognition/1/model.onnx
```

**5. Start the server**

```bash
sudo docker run --gpus=1 -it --shm-size=256m --rm -p8000:8000 -p8001:8001 -p8002:8002 -v $(pwd)/model_repository:/models nvcr.io/nvidia/tritonserver:24.08-py3 tritonserver --model-repository=/models
```

Both models reach `READY`:

![Both models READY at version 1](images/models-ready.png)

**6. Send a request**

```bash
pip install "tritonclient[http]" opencv-python numpy
python client.py
```

The client sends a photo. The detector crops the text, and the recognizer returns it:

![Client output: stop](images/client-output.png)

**7. Loading and unloading models**

Starting the server with `--model-control-mode=poll` makes Triton watch the repository folder. I moved `text_recognition` out of the repository, and Triton unloaded it without a restart while `text_detection` kept running. When I moved it back, Triton loaded it again.

![Server log: unloaded, then loaded again](images/unload-reload-log.png)

## Model control modes

| Mode | What it does | Good for |
|---|---|---|
| `none` (default) | Loads everything at startup. Changes need a restart. | Models that rarely change |
| `explicit` | Models load or unload only on request. | Full control over every change |
| `poll` | Watches the repository folder and updates by itself. | Testing. NVIDIA warns about dynamic updates in production. |

## Problems and fixes

| Problem | Fix |
|---|---|
| `wget` and `curl` to Dropbox failed with an SSL error | Downloaded in a browser, then moved the file into the folder |
| `pip` reported an externally managed environment | Used a virtual environment |
| tf2onnx could not load the GPU libraries | Hid the GPU with `CUDA_VISIBLE_DEVICES=""` |
| `docker` returned permission denied | Ran docker commands with `sudo` |

## Takeaways

- Triton serves models from a model repository: one folder per model, with a configuration file and numbered versions.
- ONNX is a common format that the ONNX Runtime backend can load.
- Two models can work as one pipeline, but here the client still makes two calls and does the cropping itself. Part 5 moves those steps into the server.
- The control mode decides who changes the loaded models: a restart (`none`), the user (`explicit`) or Triton (`poll`).

## Further reading

The official Triton documentation pages behind this part:

- [Quickstart](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/quickstart.html): set up a first model repository and server with Docker.
- [Model Repository](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html): the folder layout and the files each backend expects.
- [Model Configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html): what goes into `config.pbtxt`.
- [Model Management](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_management.html): the `none`, `explicit` and `poll` control modes.
