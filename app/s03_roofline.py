"""Stage 03 - prefill and decode are two different machines.

`./vc lore 3` for the insight. `./vc test 3` to check yourself.
"""

import torch
import time

def model_bytes(model) -> int:
    """The bytes of all the parameters of the model.

    Every forward pass reads these bytes across the memory bus.
    Add numel() * element_size() for each tensor in model.parameters().
    """
    return sum(tensor.numel() * tensor.element_size() for tensor in model.parameters())


@torch.inference_mode()
def time_prefill(model, num_tokens: int, iters: int = 10) -> float:
    """Milliseconds for ONE forward pass over a prompt of num_tokens.

    Give a (1, num_tokens) batch of token ids. Warm up first. Then put
    torch.cuda.synchronize() before and after the timed part. CUDA is
    asynchronous. Without the synchronize, you measure only the kernel
    launch, not the work.
    """
    elapsed_ms_per_run = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    token_ids = torch.randint(0, 1000, (1, num_tokens)).to(device)
    for _ in range(10):
        model(token_ids, use_cache=True)

    for _ in range(iters):
        torch.cuda.synchronize()
        start_s = time.perf_counter()
        res = model(token_ids, use_cache=True)
        torch.cuda.synchronize()
        end_s = time.perf_counter()
        elapsed_ms_per_run.append((end_s - start_s) * 1000)
    return sum(elapsed_ms_per_run) / iters

@torch.inference_mode()
def time_decode(model, context_len: int, steps: int = 40) -> float:
    """Milliseconds for each token of single-token decode, at a context of
    context_len.

    Prefill context_len tokens to make a cache. Warm up. Then time `steps`
    single-token forward passes, and give each pass the cache of the pass
    before it.

    Do NOT copy the cache inside the timed loop. A deepcopy of 28 layers of
    KV takes most of the time, and decode then looks 20% slower than it is.
    """
    elapsed_ms_per_run = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    token_ids = torch.randint(0, 1000, (1, context_len)).to(device)

    prefill = model(token_ids, use_cache=True)
    cache = prefill.past_key_values
    next_token = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    for _ in range(10):
        out = model(next_token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    for _ in range(steps):
        torch.cuda.synchronize()
        start_s = time.perf_counter()
        out = model(next_token, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        end_s = time.perf_counter()
        elapsed_ms_per_run.append((end_s - start_s) * 1000)
    return sum(elapsed_ms_per_run) / steps


def achieved_gbs(num_bytes: int, ms_per_token: float) -> float:
    """The GB/s that a read of num_bytes in ms_per_token gives.

        bytes / seconds / 1e9
        
    num_bytes: this is bytes per token
    Compare it with the peak that ./vc info measured. Decode reaches a large
    fraction of the peak, because it does almost nothing but read.
    """
    return num_bytes / (ms_per_token / 1e3) / 1e9
