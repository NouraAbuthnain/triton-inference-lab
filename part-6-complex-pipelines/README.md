# Part 6: Building complex pipelines (Stable Diffusion)

Back to the [main README](../README.md).

## What this part covers

Serving Stable Diffusion, which turns a text prompt into an image, as one Triton pipeline. It repeats a denoising step 50 times, so it cannot be an ensemble (a fixed chain like Part 5). Instead a Python model controls the flow and calls the other models from its own code. This is called **Business Logic Scripting (BLS)**. The pipeline mixes three backends.

| Model | Backend | Role |
|---|---|---|
| `text_encoder` | ONNX Runtime | Turns the prompt into embeddings (CLIP) |
| `pipeline` | Python (BLS) | Tokenizes the prompt, runs the 50-step UNet loop in PyTorch, and calls the other two models |
| `vae` | TensorRT | Decodes the final latent into a 512x512 image |

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one idle RTX A4000 (`--gpus device=1`) |
| Triton | Release 24.08, PyTorch container 24.08 for the export |
| Guide | [Part 6: Building complex pipelines](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_6-building_complex_pipelines) |

A Hugging Face account and read token are needed for the export. The token is typed only in the terminal and is not stored in this repository.

## Steps

**1. Export the two models (PyTorch container)**

```bash
sudo docker run -it --name export6 --gpus device=1 -v $(pwd):/mount nvcr.io/nvidia/pytorch:24.08-py3
pip install "transformers[onnxruntime]==4.44.2" "huggingface_hub==0.25.2" ftfy scipy
pip install diffusers==0.9.0
huggingface-cli login
cd /mount
python export.py
```

The text encoder export failed in `scaled_dot_product_attention` (the newer transformers loads CLIP with PyTorch's fast attention, which this ONNX exporter cannot convert). I made a copy of the script that loads the text encoder with plain ("eager") attention. The original `export.py` stays as in the guide.

```bash
sed 's/CLIPTextModel.from_pretrained("openai\/clip-vit-large-patch14")/CLIPTextModel.from_pretrained("openai\/clip-vit-large-patch14", attn_implementation="eager")/' export.py > export_fix.py
python export_fix.py
```

This produced `encoder.onnx` (470 MB) and `vae.onnx` (189 MB).

**2. Build the VAE engine with TensorRT (FP16, batch 1 to 8)**

```bash
trtexec --onnx=vae.onnx --saveEngine=vae.plan --minShapes=latent_sample:1x4x64x64 --optShapes=latent_sample:4x4x64x64 --maxShapes=latent_sample:8x4x64x64 --fp16
```

![trtexec result](images/trtexec-vae.png)

The engine took about 7 minutes to build (439 s) and is 106 MiB.

**3. Place the models in the repository**

```bash
mkdir model_repository/vae/1 model_repository/text_encoder/1
mv vae.plan model_repository/vae/1/model.plan
mv encoder.onnx model_repository/text_encoder/1/model.onnx
```

**4. Start the server**

The Python model needs PyTorch and the Hugging Face libraries inside the Triton container, and downloads the UNet when the server starts. I mounted a cache folder so the download is kept, but not the login token. I pinned `torch` and `numpy` myself instead of the guide's plain `pip install torch`.

```bash
mkdir -p ~/hf_cache
sudo docker run -it --name server6 --gpus device=1 --shm-size=256m --net=host -v $(pwd):/workspace/ -v $(pwd)/model_repository:/models -v ~/hf_cache:/root/.cache/huggingface/hub nvcr.io/nvidia/tritonserver:24.08-py3 bash
pip install torch==2.4.1 "numpy<2"
pip install "transformers==4.44.2" "huggingface_hub==0.25.2" ftfy scipy accelerate
pip install diffusers==0.9.0
huggingface-cli login
tritonserver --model-repository=/models
```

![All three models READY](images/models-ready.png)

**5. Run the client (SDK container, new terminal)**

```bash
sudo docker run -it --rm --net=host -v $(pwd):/workspace/ nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
python3 client.py
```

![Client output](images/client-output.png)

## Result

One request with a text prompt returned an image in 6.96 s. On the server side, the 50 denoising steps ran at about 7.5 steps per second (about 6 s):

![Denoising steps](images/denoising-steps.png)

The generated image is not included in this repository.

## Problems I fixed

| Problem | Fix |
|---|---|
| The install pulled `transformers` 5.20 and `huggingface-hub` 2.8, much newer than the pinned `diffusers==0.9.0`. | Pinned `transformers[onnxruntime]==4.44.2` and `huggingface_hub==0.25.2` before installing diffusers. |
| Text encoder export failed in `scaled_dot_product_attention`. | Loaded the text encoder with `attn_implementation="eager"` in a copy of the script. |
| A plain `pip install torch` could fetch a PyTorch too new for the driver (my concern, not tested), and numpy 2 caused the Part 5 error. | Pinned `torch==2.4.1` and `numpy<2`. |

## What I saw

- The pipeline worked end to end. Most of the time is the UNet: the 50 steps took about 6 s of the 6.96 s. The UNet runs as PyTorch code inside the Python model, so Triton does not batch or optimize it.
- An ensemble cannot repeat a step 50 times, so this needs BLS. Each model keeps its own config and backend.
- A TensorRT engine only works on the GPU type and TensorRT version it was built for. Mine was built on the RTX A4000 in the 24.08 PyTorch container, and Triton 24.08 loaded it without errors.
- Stopping the server with Ctrl+C took 30 s ("Exit timeout expired"). It happened after the work was done, and I did not investigate.
- Reading `model.py`, I noticed that after the VAE call it checks the text encoder's response for errors, not the VAE's own, so a VAE error would not be reported. It did not matter in my run.
- **Limits:** I tried only one prompt. I did not measure image quality, and I did not compare the TensorRT VAE with the ONNX version, so I did not measure that gain.
