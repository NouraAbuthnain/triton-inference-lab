# Part 8: Semantic caching (vLLM backend)

Back to the [main README](../README.md).

## What this part covers

Reusing a stored answer when a new prompt means almost the same as an earlier one, so the model does not run again. The guide patches Triton's vLLM backend with a reference semantic cache and tests it with paraphrased questions. It is a reference implementation, not an officially supported Triton feature.

| Library | Role in the cache |
|---|---|
| SentenceTransformer (`all-MiniLM-L6-v2`) | Turns each prompt into an embedding so prompts can be compared by meaning |
| Faiss | Finds the most similar earlier prompt |
| Theine | In-memory cache (LRU) that holds the stored response |

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one idle RTX A4000 (`--gpus device=1`) |
| Triton | `nvcr.io/nvidia/tritonserver:24.08-vllm-python-py3`, `vllm_backend` branch `r24.08` |
| Sample model | `facebook/opt-125m` |
| Guide | [Part 8: Semantic caching](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_8-semantic_caching) |

## Steps

**1. Clone the backend and find a release the patch fits**

On the latest code the patch failed in `src/model.py`, with nothing changed. I saved the patch and tested it against each 24.xx release branch (`git apply --check` changes nothing). It fits 24.08 to 24.11, and I used `r24.08` to match the other parts.

```bash
git clone https://github.com/triton-inference-server/vllm_backend.git
cd vllm_backend
curl -s https://raw.githubusercontent.com/triton-inference-server/tutorials/refs/heads/main/Conceptual_Guide/Part_8-semantic_caching/artifacts/semantic_cache.patch -o /tmp/semantic_cache.patch
for b in $(git branch -r | grep "origin/r24" | sed "s|origin/||"); do git checkout -q $b && git apply --check /tmp/semantic_cache.patch 2>/dev/null && echo "$b: patch OK" || echo "$b: fails"; done
```

![Patch fits r24.08 to r24.11](images/patch-branches.png)

```bash
git checkout r24.08
git apply -v /tmp/semantic_cache.patch
```

**2. Start the vLLM container with the patched backend**

```bash
mkdir -p ~/hf_cache
sudo docker run --gpus device=1 -it --net=host --rm --name server8 --shm-size=1G --ulimit memlock=-1 --ulimit stack=67108864 -v $(pwd)/src/:/opt/tritonserver/backends/vllm -v $(pwd)/samples/model_repository:/workspace/model_repository -v ~/hf_cache:/root/.cache/huggingface/hub -w /workspace nvcr.io/nvidia/tritonserver:24.08-vllm-python-py3
```

The guide's plain `pip install` replaced the container's own packages with much newer ones (PyTorch 2.3.1 became 2.14.1, transformers 4.44.1 became 5.20.2), and pip warned that vLLM needs `torch==2.3.1`. I started a fresh container and pinned the container's versions:

```bash
pip install "torch==2.3.1" "transformers==4.44.1" "huggingface-hub==0.24.6" "tokenizers==0.19.1" "anyio==4.4.0" "h11<0.15" "sentence-transformers==3.0.1" faiss_gpu "theine<2"
```

**3. Fix the cache error**

With Theine 2.0.0, `vllm_model` did not load: `Cache.__init__() got an unexpected keyword argument 'policy'`. The patch creates the cache with `Cache(policy="lru", size=1000)`, which the older Theine accepts. Installing `"theine<2"` (0.5.1) fixed it.

![Theine error](images/theine-error.png)

```bash
tritonserver --model-repository=model_repository/
```

![vllm_model READY](images/model-ready.png)

**4. Send the requests (second terminal)**

Three questions from the guide (a new one, then two paraphrases) plus an unrelated one to check that the cache only answers similar prompts. All used `temperature 0` and `max_tokens 100`.

```bash
time curl -X POST localhost:8000/v2/models/vllm_model/generate -d '{"text_input": "What is the capital of France?", "parameters": {"stream": false, "temperature": 0, "max_tokens": 100}}'
time curl -X POST localhost:8000/v2/models/vllm_model/generate -d '{"text_input": "Which city is the capital of France?", "parameters": {"stream": false, "temperature": 0, "max_tokens": 100}}'
time curl -X POST localhost:8000/v2/models/vllm_model/generate -d '{"text_input": "Name the capital city of France.", "parameters": {"stream": false, "temperature": 0, "max_tokens": 100}}'
time curl -X POST localhost:8000/v2/models/vllm_model/generate -d '{"text_input": "How do plants make food from sunlight?", "parameters": {"stream": false, "temperature": 0, "max_tokens": 100}}'
```

## Results

| Request | Time (real) | Result |
|---|---|---|
| 1. What is the capital of France? | 0.399 s | Cache miss: the model ran |
| 2. Which city is the capital of France? | 0.033 s | Cache hit: same text as request 1 |
| 3. Name the capital city of France. | 0.032 s | Cache hit: same text as request 1 |
| 4. How do plants make food from sunlight? | 0.370 s | Cache miss: new answer |

![Timed requests](images/timed-requests.png)

The two paraphrases were about 12 times faster and returned exactly the stored answer. The unrelated question was not matched. The times include the HTTP call, one run each. The sample model is tiny (125M parameters) and repeats itself, so the text looks odd; the speed-up is what matters. The guide's time was about 1.1 s because the hardware differs.

## Problems I fixed

| Problem | Fix |
|---|---|
| The patch failed on the current `vllm_backend` main branch. | Tested the patch against the 24.xx release branches and used `r24.08`. |
| The guide's `pip install` replaced torch 2.3.1 with 2.14.1 and transformers with 5.20.2. | Fresh container and an install with the container's versions pinned. |
| `vllm_model` UNAVAILABLE: unexpected keyword argument `policy` (Theine 2.0.0). | Installed Theine below 2 (0.5.1). |

## Limits

- The cache looks only at the prompt, not at settings such as `max_tokens` or `temperature`, so the same question with different settings would still get the stored answer.
- A match depends on the embedding model and the threshold (0.25 here). I did not test other values.
- It is a reference implementation from the guide. It needed an older Theine and a matching release branch to run.
