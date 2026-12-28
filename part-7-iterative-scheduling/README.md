# Part 7: Iterative scheduling (GPT-2)

Back to the [main README](../README.md).

## What this part covers

Serving GPT-2, which writes text one token at a time, and seeing what iterative scheduling changes. Both models load the same GPT-2 and use the Python backend. They differ in how a request is scheduled.

| Model | How it generates | Setting that matters |
|---|---|---|
| `simple-gpt2` | One `execute` call loops until every request in the batch has all its tokens | Dynamic batching (batch of up to 8) |
| `iterative-gpt2` | One `execute` call makes only one token, then puts the request back in the queue | `iterative_sequence: true` in a `sequence_batching` block |

## Environment

| Item | Value |
|---|---|
| Machine | Ubuntu workstation, one idle RTX A4000 (`--gpus device=1`) |
| Triton | Release 24.08 (Triton 24.04 or newer is required) |
| Guide | [Part 7: Iterative scheduling](https://github.com/triton-inference-server/tutorials/tree/main/Conceptual_Guide/Part_7-iterative_scheduling) |

GPT-2 is a public model, so no Hugging Face login was needed.

## Steps

**1. Start the server**

```bash
sudo docker run -it --name server7 --gpus device=1 --shm-size=256m --net=host -v $(pwd):/workspace/ -v $(pwd)/model_repository:/models -v ~/hf_cache:/root/.cache/huggingface/hub nvcr.io/nvidia/tritonserver:24.08-py3 bash
pip install torch==2.4.1 "numpy<2"
pip install "transformers[torch]==4.44.2" "huggingface_hub==0.25.2"
tritonserver --model-repository=/models
```

The grep below shows the one setting only `iterative-gpt2` has:

```bash
grep -rn "iterative\|from_pretrained\|max_batch_size" model_repository
```

**2. Run the client on both models (SDK container, new terminal)**

The client sends two requests at once and shows one progress bar for each (128 tokens each). It does not stop by itself, so I stopped it with Ctrl+C.

```bash
sudo docker run -it --rm --net=host -v $(pwd):/workspace/ nvcr.io/nvidia/tritonserver:24.08-py3-sdk bash
pip3 install tqdm
python3 client/client.py --model simple-gpt2
python3 client/client.py --model iterative-gpt2
```

**3. Clean up**

```bash
exit
sudo docker rm server7
nvidia-smi
```

## Results

With `simple-gpt2`, one request moves ahead while the other waits (96/128 against 0/128):

![simple-gpt2](images/simple-gpt2.png)

With `iterative-gpt2`, both bars move together (75/128 and 66/128) and both end at 128/128:

![iterative-gpt2](images/iterative-gpt2.png)

## What I saw

- With the simple model, one request's tokens finish before the other's. With the iterative model, the two requests are generated together.
- The reason, from the config and model code: the iterative model makes one token per `execute` call and then reschedules the request, so Triton can mix requests between steps. A new request does not have to wait for another to finish all its tokens.
- **Limits:** the runs were about one second long, so I cannot give a reliable speed comparison. I only compared the order in which tokens were produced. I did not test adding a request while another was running, did not read the generated text, and used only the client's default input.

## Problem I met

After Ctrl+C the client did not return to the prompt. The traceback ended in `threading.py` (`lock.acquire()`). Pressing Ctrl+\ force-quit the client, and I started it again. The cause looks like a client thread that keeps running; I did not read the client code to confirm. The server was not affected.
