# Part 2: Improving resource utilization

Back to the [main README](../README.md).

## What this part covers

How to serve more requests on the same GPU. I tested the Part 1 text recognizer with two Triton features: **dynamic batching**, which groups waiting requests into one batch, and **instance groups**, which run more than one copy of the model at the same time.

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one shared NVIDIA RTX A4000 |
| Triton | Release 24.08 (server and SDK containers) |
| Guide | [Part 2: Improving resource utilization](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_2-improving_resource_utilization) |

## Steps

**1. Export the recognizer with a dynamic batch size**

Batching needs a flexible first dimension. I copied the Part 1 export script and added `dynamic_axes`, then ran it in the PyTorch container.

```bash
cp export_str.py export_str_dynamic.py
sed -i 's|"str.onnx", verbose=True)|"str_dynamic.onnx", verbose=True, dynamic_axes={"input.1":[0],"308":[0]})|' export_str_dynamic.py
sudo docker run -it --gpus all --shm-size=1g -v $(pwd):/workspace nvcr.io/nvidia/pytorch:24.08-py3
python export_str_dynamic.py
```

The saved model has a named batch dimension instead of a fixed 1:

![Dynamic batch dimension](images/dynamic-batch-dim.png)

**2. Prepare three configurations**

The model goes in `model_repository/text_recognition/1/model.onnx`. The guide's config turns on both features, so I saved it and made two simpler copies to compare.

| Test | Config change | What it adds |
|---|---|---|
| 1. Baseline | none (`max_batch_size: 8` only) | One request at a time, one instance |
| 2. Dynamic batching | `dynamic_batching { }` | Groups waiting requests into one batch |
| 3. Batching + instances | `dynamic_batching { }` and `instance_group { count: 2, kind: KIND_GPU }` | Two copies of the model in parallel |

**3. Run each test**

For each test I copied one config into the repository, started the server on one GPU, and measured it from the SDK container.

```bash
cp cfg_baseline.pbtxt model_repository/text_recognition/config.pbtxt
sudo docker run --gpus=1 -it --shm-size=256m --rm -p8000:8000 -p8001:8001 -p8002:8002 -v $(pwd)/model_repository:/models nvcr.io/nvidia/tritonserver:24.08-py3 tritonserver --model-repository=/models
```

```bash
sudo docker run -it --net=host -v $(pwd):/workspace/ nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
perf_analyzer -m text_recognition -b 2 --shape input.1:1,32,100 --concurrency-range 2:16:2 --percentile=95
```

Before each run I checked that the right config was loaded:

```bash
curl -s localhost:8000/v2/models/text_recognition/config | python3 -m json.tool | grep -A6 instance_group
```

![Test 3 config check](images/instance-config-check.png)

## Results

At the highest load (16 requests at once). Throughput is inferences per second, latency is the 95th percentile.

| Setup | Throughput | p95 latency | Time in queue | Model compute |
|---|---|---|---|---|
| 1. Baseline | 518 infer/sec | 62.0 ms | 57.4 ms | 3.8 ms |
| 2. Dynamic batching | 1,130 infer/sec | 28.5 ms | 20.7 ms | 7.0 ms |
| 3. Batching + 2 instances | 1,229 infer/sec | 31.8 ms | 12.5 ms | 12.9 ms |

![Baseline](images/test1-baseline.png)
![Dynamic batching](images/test2-dynamic-batching.png)
![Batching and two instances](images/test3-batching-two-instances.png)

## What I saw

- Without batching, requests wait in a queue for one instance. Most of the latency was queue time, not model compute.
- Dynamic batching gave the big gain: about 2.2 times the throughput at less than half the latency.
- A second instance added only about 9% more throughput, and latency rose a little. Both instances share one GPU, so each run takes longer.
- My numbers are lower than the guide's. It used an A100, and I used an RTX A4000 that other containers also share. The pattern is the same.
