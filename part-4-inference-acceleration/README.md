# Part 4: Inference acceleration

Back to the [main README](../README.md).

## What this part covers

Making the model itself run faster on the GPU. Triton runs a model through a backend, and each backend has its own acceleration options. The text recognizer is an ONNX model, so I used the ONNX Runtime backend and compared three setups with the same measurement.

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one shared NVIDIA RTX A4000 |
| Triton | Release 24.08 (server and SDK containers), ONNX Runtime backend |
| Guide | [Part 4: Inference acceleration](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_4-inference_acceleration) |

## Steps

**1. Set up the folder**

```bash
cp -r ../Part_2-improving_resource_utilization/model_repository .
ls sample_configs
```

**2. Prepare three configurations**

The guide runs these tests without dynamic batching, with one instance and a maximum batch of 16. It has no plain baseline file, so I made one from the CUDA sample by removing its tuning lines.

| Test | Config | What it changes |
|---|---|---|
| 1. Baseline | `cfg_baseline.pbtxt` (made by me) | Plain ONNX Runtime on the GPU |
| 2. CUDA options | `ORT_cuda_ep_config.pbtxt` | Searches for the fastest convolution algorithm and sets a GPU memory limit |
| 3. TensorRT FP16 | `ORT_TRT_config.pbtxt` | Hands the model to TensorRT, which fuses layers and uses half precision (FP16) |

```bash
grep -v '^parameters' sample_configs/ORT_cuda_ep_config.pbtxt > cfg_baseline.pbtxt
cp cfg_baseline.pbtxt model_repository/text_recognition/config.pbtxt
```

**3. Run each test**

For each test I copied the config in, started the server on one GPU, and measured from the SDK container at 2 requests at once. For tests 2 and 3 only the `cp` line changes.

```bash
cp sample_configs/ORT_TRT_config.pbtxt model_repository/text_recognition/config.pbtxt
sudo docker run --rm --gpus=1 --net=host -v $(pwd)/model_repository:/models nvcr.io/nvidia/tritonserver:24.08-py3 tritonserver --model-repository=/models
```

```bash
sudo docker run -it --rm --net=host nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
perf_analyzer -m text_recognition -b 16 --shape input.1:1,32,100 --concurrency-range 2
```

The TensorRT test takes longer to load, because TensorRT builds its engine during the warmup request in its config.

## Results

| Setup | Throughput | Avg latency | p99 latency | Queue | Model compute |
|---|---|---|---|---|---|
| 1. Baseline | 1,470 infer/sec | 21.8 ms | 23.3 ms | 10.1 ms | 10.8 ms |
| 2. CUDA options | 1,468 infer/sec | 21.8 ms | 23.7 ms | 10.1 ms | 10.8 ms |
| 3. TensorRT FP16 | 4,611 infer/sec | 6.9 ms | 7.7 ms | 3.0 ms | 3.4 ms |

![Baseline](images/baseline.png)
![CUDA options](images/cuda-options.png)
![TensorRT FP16](images/tensorrt-fp16.png)

## What I saw

- The CUDA options changed nothing for this model (1,470 against 1,468 infer/sec).
- TensorRT with FP16 gave about 3.1 times the throughput at about a third of the latency. The model computes about 3 times faster, and the queue shrinks too because each request finishes sooner.
- The guide's A100 run showed a similar jump (about 2.8 times). My numbers are lower on the RTX A4000, but the pattern is the same.
- **Limits:** I only measured speed. FP16 uses lower precision, and I did not check that the text predictions stayed the same. Dynamic batching was off in these runs. I did not test the OpenVINO (CPU), `trtexec` or Model Navigator parts of the guide.
