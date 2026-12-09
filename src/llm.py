"""Model loading and batched generation with vLLM (Kaggle T4: fp16, one 4B model at a time)."""
import gc
import os

from common import SEED

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
MAX_MODEL_LEN = 4096      # statements are < 200 characters; room for instructions, few-shot and CoT
GPU_MEMORY = 0.90


def load_llm(model_id, max_model_len=MAX_MODEL_LEN, seed=SEED):
    """vLLM engine in fp16 (T4 has no bf16), text only (the image encoder gets no inputs)."""
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # engine in-process, so release_gpu frees it
    from vllm import LLM
    return LLM(model=model_id, dtype="float16", max_model_len=max_model_len, gpu_memory_utilization=GPU_MEMORY,
               seed=seed, limit_mm_per_prompt={"image": 0})


def release_gpu():
    """Free cached GPU memory once no engine is referenced any more."""
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def generate(llm, conversations, temperature=0.0, max_tokens=1024, n=1, seed=SEED):
    """Generate for a batch of chat conversations. Returns one dict per conversation:
    outputs (n texts), mean generated tokens, whether any output hit max_tokens."""
    from vllm import SamplingParams
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, seed=seed)
    results = llm.chat(conversations, params, use_tqdm=True)
    return [{"outputs": [c.text for c in r.outputs],
             "n_tokens": sum(len(c.token_ids) for c in r.outputs) / len(r.outputs),
             "truncated": any(c.finish_reason == "length" for c in r.outputs)} for r in results]


def generate_with(model_id, batches, **sampling):
    """Load a model, generate for every named batch of conversations ({"val": [...], "test": [...]}), free the GPU."""
    llm = load_llm(model_id)
    results = {name: generate(llm, conversations, **sampling) for name, conversations in batches.items()}
    del llm                # the only reference: the engine can be collected
    release_gpu()
    return results
