"""Stage 02 - the KV cache.

`./vc lore` for the insight. `./vc test` to check yourself.
"""

import torch


@torch.inference_mode()
def cached_generate(model, tokenizer, prompt: str, max_tokens: int) -> list[int]:
    """The same tokens as stage 01, with O(N) work, not O(N^2).

    Outline:
        prefill = model(prompt_ids, use_cache=True)   # PREFILL: the prompt, one time
        cache = prefill.past_key_values
        next_token = argmax(prefill.logits[0, -1])
        loop:
            decode = model(next_token.view(1, 1), past_key_values=cache,
                           use_cache=True)           # DECODE: one token each pass
            cache = decode.past_key_values
            next_token = argmax(decode.logits[0, -1])

    Two traps:
      - Make a NEW cache for each call. A cache from an earlier call corrupts
        the next request, and a check tests for that.
      - The model must know the absolute position of the new token. HF gets
        it from the length of the cache. When you write your own attention in
        stage 07, you must give it yourself. Note that dependency now.
    """
    def fetch_stop_tokens(model):
        stop_tokens = model.generation_config.eos_token_id
        if isinstance(stop_tokens, list):
            return stop_tokens
        return [stop_tokens]
    output = []
    device = next(model.parameters()).device
    token_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prefill = model(token_ids, use_cache=True)
    cache = prefill.past_key_values
    next_token = prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    if next_token in (fetch_stop_tokens(model)):
        return output
    output.append(next_token.item())
    for _ in range(max_tokens - 1):
        out = model(next_token, past_key_values=cache, use_cache=True)
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        cache = out.past_key_values
        if next_token in (fetch_stop_tokens(model)):
            break
        output.append(next_token.item())
    
    return output


def kv_bytes_per_token(config) -> int:
    """The bytes of KV cache for one token, for a bf16 cache.

        2 (K and V) * layers * num_key_value_heads * head_dim * 2 bytes

    Read `num_key_value_heads`, NOT `num_attention_heads`. Under GQA they are
    different by 4 to 8 times, and every memory budget from stage 06 on uses
    this number. head_dim can be a field of the config, or hidden_size //
    num_attention_heads.
    """
    head_dim = (getattr(config, "head_dim", None) or config.hidden_size // config.num_key_value_heads)
    bytes_per_value = 2
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * bytes_per_value