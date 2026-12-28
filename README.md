# Triton Inference Lab

Practical walkthrough of NVIDIA Triton Inference Server, following the official [Conceptual Guide](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide). Covers model repositories, dynamic batching, ensembles, TensorRT optimization and LLM serving.

Independent hands-on notes and measurements. Not affiliated with NVIDIA.

The full write-up with every step and screenshot is the [hands-on report (PDF)](report/Triton-Conceptual-Guide-Report.pdf).

## Table of contents

- [About](#about)
- [Highlights](#highlights)
- [Work completed](#work-completed)
- [Skills demonstrated](#skills-demonstrated)
- [Environment and getting started](#environment-and-getting-started)
- [Lessons learned](#lessons-learned)
- [Roadmap](#roadmap)
- [Acknowledgments](#acknowledgments)

## About

Training a model is only half of the work. The model must also be served so that other applications can use it reliably and quickly. Triton Inference Server is NVIDIA's open-source server for this purpose.

Each model is placed in a model repository with a configuration file. Triton loads it, and clients send requests over HTTP or gRPC. The Conceptual Guide then shows how to improve performance and how to build larger systems from several models. This repository documents the setup, measurements and issues from working through each part.

## Highlights

| Experiment | Result |
|---|---|
| Dynamic batching (Part 2) | About 2.2x throughput at less than half the latency |
| Second model instance (Part 2) | About 9% more throughput, since both instances share one GPU |
| TensorRT with FP16 (Part 4) | About 3.1x throughput at about one third of the latency |
| Stable Diffusion pipeline (Part 6) | One image in about 7 seconds on a single RTX A4000 |
| Iterative scheduling (Part 7) | Concurrent requests generate tokens at the same time |

Measurements were taken on a shared RTX A4000. They are lower than the guide's A100 figures, but the patterns are the same.

## Work completed

**Part 1: Deploying models.** Served two models together to read text in a photo: EAST for text detection and a recognizer for reading it. Converted both models to ONNX, built the model repository, wrote the configurations, and loaded and unloaded models on a running server. [Details](part-1-model-deployment/README.md).

**Part 2: Resource utilization.** Evaluated dynamic batching, which groups requests, and instance groups, which run more than one copy of a model. [Details](part-2-resource-utilization/README.md).

**Part 3: Configuration search.** Measured many configurations against a 10 ms latency budget. Model Analyzer did not run to completion in this environment (the cause was not identified), so I performed the equivalent search manually with `perf_analyzer`. [Details](part-3-configuration-search/README.md).

**Part 4: Inference acceleration.** Compared ONNX Runtime options on the same model. The CUDA options made no difference, while TensorRT with FP16 gave the largest gain. Only speed was measured, not whether predictions stayed identical. [Details](part-4-inference-acceleration/README.md).

**Part 5: Ensembles.** Moved cropping, recognition and decoding into the server, so that a client sends one request and receives the text. The output contained noisy fragments, and the cause was not confirmed. [Details](part-5-ensembles/README.md).

**Part 6: Complex pipelines (Stable Diffusion).** Some pipelines contain loops, so an ensemble is not enough. A Python model controls the flow and calls the text encoder (ONNX Runtime) and the VAE (TensorRT). This pattern is called Business Logic Scripting. Most of the time is spent in the 50-step denoising loop, which runs as plain PyTorch. [Details](part-6-complex-pipelines/README.md).

**Part 7: Iterative scheduling (GPT-2).** With the simple model, one request finishes its tokens before the next request starts. With iterative scheduling, the model generates one token per call and returns the request to the queue, so concurrent requests progress together. [Details](part-7-iterative-scheduling/README.md).

**Part 8: Semantic caching (vLLM backend).** A cache that returns a stored answer when a new prompt is close in meaning to an earlier one. On the sample model, two paraphrased questions were answered about 12 times faster (0.399 s to about 0.033 s), while an unrelated question was not matched. The patch needed a matching release branch (`r24.08`) and an older Theine to run. [Details](part-8-semantic-caching/README.md).

## Skills demonstrated

- Triton model repositories and `config.pbtxt` configuration
- Model export to ONNX and TensorRT engine building
- Dynamic batching, instance groups and benchmarking with `perf_analyzer`
- Ensemble models and Python backend pipelines (Business Logic Scripting)
- Containerized GPU workflows with Docker on a shared multi-GPU workstation
- Troubleshooting dependency and version conflicts

## Environment and getting started

**Requirements:** Linux, Docker, an NVIDIA GPU with the NVIDIA Container Toolkit, and a clone of the guide.

```bash
git clone https://github.com/triton-inference-server/tutorials.git
```

My environment: Ubuntu workstation with four NVIDIA RTX A4000 GPUs (16 GB each) and the 24.08 Triton containers (server, SDK and vLLM images). Part 1 follows the guide's Quickstart style, where the container runs `tritonserver` directly (see the Part 1 folder). On this shared machine, the later parts ran on one idle GPU, selected with `--gpus device=N`. The container opens a shell, and the server is started inside it:

```bash
sudo docker run -it --gpus device=1 --shm-size=256m --net=host -v $(pwd):/workspace/ -v $(pwd)/model_repository:/models nvcr.io/nvidia/tritonserver:24.08-py3 bash
```

Inside the container, start the server on a model repository:

```bash
tritonserver --model-repository=/models
```

Requests are then sent from a second terminal, usually inside the SDK container (`nvcr.io/nvidia/tritonserver:24.08-py3-sdk`). The steps for each part are in the guide.

Model files, downloaded weights and access tokens are not included in this repository.

## Repository layout

```
part-1-model-deployment/       Part 1: commands, notes and screenshots
part-2-resource-utilization/   Part 2
part-3-configuration-search/   Part 3 (includes perf.yaml)
part-4-inference-acceleration/ Part 4
part-5-ensembles/              Part 5
part-6-complex-pipelines/      Part 6
part-7-iterative-scheduling/   Part 7
part-8-semantic-caching/       Part 8
report/                        Hands-on report (PDF)
```

## Lessons learned

- **Measure instead of assuming.** The same setting improved one model and had no effect on another.
- **Pin package versions.** Unpinned installs repeatedly pulled in versions that were too new and broke the setup.
- **Keep the configuration consistent with the model.** Input names, shapes and data types in the config must match the exported model.
- **State the limits.** Each result notes what was not tested, so that it is not read as more than it is.

## Roadmap

- [x] Add the Part 8 results
- [x] Add a folder for each part with the commands and screenshots

## Acknowledgments

Thanks to NVIDIA for [Triton Inference Server](https://github.com/triton-inference-server/server) and its Conceptual Guide, which this repository follows.

**Author:** Noura Abuthnain
