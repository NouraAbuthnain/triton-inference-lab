# Part 3: Optimizing the Triton configuration

Back to the [main README](../README.md).

## What this part covers

Finding the best settings for the text recognizer without guessing. The guide uses **Model Analyzer**, a tool that tries many configurations and checks each against a latency budget. My budget was 10 ms (p99 latency).

**Model Analyzer crashed on this workstation** (segmentation fault, cause not found), so I ran the same kind of search by hand with `perf_analyzer`. The table and chart below are from my own measurements, not from the tool.

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one shared NVIDIA RTX A4000 |
| Triton | Release 24.08 (server and SDK containers), Model Analyzer 1.43.0 |
| Guide | [Part 3: Optimizing Triton configuration](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_3-optimizing_triton_configuration) |

## Steps

**1. Reuse the Part 2 model repository**

```bash
cp -r ../Part_2-improving_resource_utilization/model_repository .
```

**2. Tell the tool the input shape**

The guide mentions a `perf.yaml` file but does not show it, so I wrote it from the Model Analyzer docs. A copy is in this folder: [perf.yaml](perf.yaml).

**3. Start the SDK container, which has `perf_analyzer`**

I shared the Docker socket so the tool could start Triton itself, then installed Model Analyzer.

```bash
sudo docker run -it --gpus=1 --net=host -v /var/run/docker.sock:/var/run/docker.sock -v $(pwd):$(pwd) -w $(pwd) nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
pip3 install triton-model-analyzer
```

**4. Run the search (it crashed)**

```bash
model-analyzer profile --model-repository $(pwd)/model_repository --profile-models text_recognition --triton-launch-mode=docker --triton-docker-image nvcr.io/nvidia/tritonserver:24.08-py3 --output-model-repository-path $(pwd)/output --override-output-model-repository -f perf.yaml --latency-budget 10 --run-config-search-mode quick
```

![Segmentation fault](images/model-analyzer-crash.png)

I checked the Docker socket and Python Docker access (both worked) and ran with `python3 -X faulthandler`. The crash is inside the tool's own GPU setup (numba), which works on its own. I did not find the cause, and fixing it would mean changing the container or the shared workstation, so I stopped there.

**5. Do the search by hand**

Three instance counts with the same dynamic batching (`max_batch_size: 8`), measured at 2 to 16 requests at once:

```bash
sed 's/count: 2/count: 1/' model_repository/text_recognition/config.pbtxt > cfg_1inst.pbtxt
cp model_repository/text_recognition/config.pbtxt cfg_2inst.pbtxt
sed 's/count: 2/count: 4/' model_repository/text_recognition/config.pbtxt > cfg_4inst.pbtxt
```

For each setup I copied its config in, restarted the server, and ran:

```bash
perf_analyzer -m text_recognition -b 2 --shape input.1:1,32,100 --concurrency-range 2:16:2 --percentile=99
```

## Results (by hand, not by Model Analyzer)

| Instances | Best within 10 ms | Peak throughput | Queue / compute at concurrency 16 |
|---|---|---|---|
| 1 | 530 infer/sec at 8.5 ms | 1,132 infer/sec at 14.7 ms | 21.1 ms / 7.1 ms |
| 2 | none (lowest was 10.1 ms) | 1,248 infer/sec at 33.3 ms | 12.3 ms / 12.7 ms |
| 4 | none (lowest was 10.8 ms) | 1,111 infer/sec at 47.3 ms | 6.1 ms / 22.0 ms |

![Hand search chart](images/hand-search-chart.png)

Raw outputs: [1 instance](images/1-instance.png), [2 instances](images/2-instances.png), [4 instances](images/4-instances.png).

## What I saw

- With 1 instance, 2 requests at once stayed under the 10 ms budget. Higher load added throughput but broke the budget.
- More instances shrank the queue time (21 ms with 1, 6 ms with 4) but made each request compute longer (7 ms with 1, 22 ms with 4), because all instances share one GPU.
- Two instances gave the highest peak throughput, about 10% above one, at more than twice the latency. Four instances were worse than two.
- The best settings depend on the model and the GPU, which is why Model Analyzer measures instead of guessing.
- I only tested concurrency 2 to 16 and instance counts 1, 2 and 4 with max batch size 8. The tool would also have varied the batch size.
