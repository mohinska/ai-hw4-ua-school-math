"""Model loading and batched generation with transformers (Kaggle GPU T4 x2, one model at a time)."""
import gc

from tqdm.auto import tqdm

from common import SEED

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
# Gemma 3 overflows in float16 and T4 has no bfloat16 -> float32 (~17 GB, layers split over both GPUs).
# Not vLLM: its Triton attention needs 80 KB shared memory for head size 256 in float32, T4 has 64 KB.
DTYPE = "float32"
ATTENTION = "sdpa"        # PyTorch attention kernels, run in float32 on T4 without Triton
MAX_MODEL_LEN = 4096      # statements are < 200 characters; room for instructions, few-shot and CoT
BATCH_SIZE = 16           # sequences per batch: KV cache of 16 x ~1.2k tokens in float32 is ~4.3 GB


def load_model(model_id, adapter=None, qlora=False):
    """Model on all visible GPUs (device_map="auto") and its tokenizer with left padding for batched generation.
    adapter: a LoRA adapter (local folder or Hugging Face repo) merged into the weights, e.g. the model from 06.
    qlora: the base in 4 bits (NF4, double quantization, bitsandbytes) prepared for LoRA training (QLoRA, Dettmers et al.,
    2023); computation in bfloat16 where the GPU has it, else float32 (T4; Gemma 3 overflows in float16)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if qlora:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                          bnb_4bit_compute_dtype=compute)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quantization, dtype=compute,
                                                     device_map="auto", attn_implementation=ATTENTION)
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True), tokenizer
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, DTYPE), device_map="auto",
                                                 attn_implementation=ATTENTION)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tokenizer


def stop_ids(model):
    """Token ids that end an answer (Gemma: <eos> and <end_of_turn>)."""
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def generated_length(tokens, stops):
    """Tokens up to and including the first stop token; None if the answer never stopped (truncated)."""
    for i, token in enumerate(tokens):
        if token in stops:
            return i + 1
    return None


def generate_batch(model, tokenizer, conversations, temperature, max_tokens, n):
    """One padded batch -> per conversation: n texts, mean generated tokens, whether any hit max_tokens."""
    import torch
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    # Gemma's generation_config samples by default (top_k=64, top_p=0.95): greedy must be asked for explicitly
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_tokens, num_return_sequences=n, **sampling)
    new_tokens = out[:, inputs["input_ids"].shape[1]:].tolist()
    stops = stop_ids(model)
    lengths = [generated_length(tokens, stops) for tokens in new_tokens]
    results = []
    for i in range(len(conversations)):
        rows = range(i * n, (i + 1) * n)   # generate() puts the n samples of a prompt next to each other
        results.append({
            "outputs": [tokenizer.decode(new_tokens[r][:lengths[r]], skip_special_tokens=True).strip() for r in rows],
            "n_tokens": sum(lengths[r] or max_tokens for r in rows) / n,
            "truncated": any(lengths[r] is None for r in rows),
        })
    return results


def generate(model, tokenizer, conversations, temperature=0.0, max_tokens=1024, n=1, seed=SEED,
             batch_size=BATCH_SIZE):
    """Generate for a list of chat conversations in batches of batch_size sequences (batch_size // n prompts,
    so n samples per prompt do not grow the KV cache). Returns one dict per conversation:
    outputs (n texts), mean generated tokens, whether any output hit max_tokens."""
    import torch
    torch.manual_seed(seed)
    prompts_per_batch = max(1, batch_size // n)
    results = []
    for start in tqdm(range(0, len(conversations), prompts_per_batch), desc="batches"):
        results += generate_batch(model, tokenizer, conversations[start:start + prompts_per_batch],
                                  temperature, max_tokens, n)
    return results


def generate_runs(model_id, runs, on_done=None, adapter=None):
    """Load a model once and generate every named run: {name: {"conversations": [...], "sampling": {...}}}.
    on_done(name, generations) is called after each run (to save it before the next one), then the GPUs are freed.
    adapter: LoRA adapter merged into the model (see load_model). Returns {name: generations}."""
    import torch
    model, tokenizer = load_model(model_id, adapter)
    results = {}
    for name, run in runs.items():
        results[name] = generate(model, tokenizer, run["conversations"], **run["sampling"])
        if on_done:
            on_done(name, results[name])
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def generate_with(model_id, batches, adapter=None, **sampling):
    """Load a model, generate for every named batch of conversations ({"val": [...], "test": [...]}) with the same
    sampling, free the GPUs."""
    runs = {name: {"conversations": conversations, "sampling": sampling} for name, conversations in batches.items()}
    return generate_runs(model_id, runs, adapter=adapter)


if __name__ == "__main__":
    assert generated_length([5, 7, 106, 0], {1, 106}) == 3
    assert generated_length([5, 7, 8], {1, 106}) is None
    print("llm.py self-check passed")
