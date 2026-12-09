"""Model loading and batched generation with vLLM (Kaggle GPU T4 x2, one model at a time)."""
import gc
import os

from common import SEED

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
# vLLM refuses Gemma 3 in float16 (activations overflow) and T4 has no bfloat16 -> float32.
# 4B params in float32 = ~17 GB, more than one T4 -> split over both GPUs (tensor parallel).
DTYPE = "float32"
MAX_MODEL_LEN = 4096      # statements are < 200 characters; room for instructions, few-shot and CoT
GPU_MEMORY = 0.90


def load_llm(model_id, max_model_len=MAX_MODEL_LEN, seed=SEED):
    """vLLM engine on all visible GPUs, text only (the image encoder gets no inputs)."""
    import torch
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # engine core in-process: easier to shut down
    from vllm import LLM
    return LLM(model=model_id, dtype=DTYPE, tensor_parallel_size=torch.cuda.device_count(),
               max_model_len=max_model_len, gpu_memory_utilization=GPU_MEMORY, seed=seed,
               limit_mm_per_prompt={"image": 0})


def shutdown_llm(llm):
    """Stop the engine and its GPU workers, then free the memory, so the next model fits."""
    import torch
    from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel
    llm.llm_engine.engine_core.shutdown()
    destroy_model_parallel()
    destroy_distributed_environment()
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
    """Load a model, generate for every named batch of conversations ({"val": [...], "test": [...]}), shut it down."""
    llm = load_llm(model_id)
    results = {name: generate(llm, conversations, **sampling) for name, conversations in batches.items()}
    shutdown_llm(llm)
    return results
