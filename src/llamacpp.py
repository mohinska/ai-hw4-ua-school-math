"""Faster generation with llama.cpp: the model (merged with its LoRA adapter) is converted to GGUF q8_0 and served
by llama-server, which batches parallel requests. Same inputs and outputs as llm.generate.
Why it runs Gemma 3 on T4: q8_0 weights, int8 matrix products with float32 accumulation and a float32 residual
stream (no float16 overflow as in transformers). q8_0 is not bit-identical to float32: check val accuracy."""
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from tqdm.auto import tqdm

from common import SEED

LLAMA_TAG = "b13209"              # llama.cpp release the notebooks were run with
LLAMA_DIR = "/tmp/llama.cpp"
SERVER = f"{LLAMA_DIR}/build/bin/llama-server"
GGUF_DIR = "/tmp/gguf"            # outside /kaggle/working: exports are large and are not outputs
QUANT = "q8_0"                    # ~8.5 bits per weight, near-lossless; lower quants lose accuracy
PARALLEL = 16                     # requests decoded together (server slots)
CTX_PER_SLOT = 2048               # prompt (<500 tokens) + up to 1024 generated tokens
PORT = 18080                       # not 8080: Colab serves its own UI there
URL = f"http://127.0.0.1:{PORT}"
TOKENIZER_FILES = ["tokenizer*", "special_tokens_map.json", "added_tokens.json", "chat_template*"]


def run(command, **kwargs):
    """Run a build or conversion step quietly; on failure raise with the end of its error output."""
    done = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if done.returncode:
        raise RuntimeError(f"{' '.join(command[:3])} failed:\n{(done.stderr or done.stdout)[-3000:]}")
    return done.stdout.strip()


def build():
    """Clone llama.cpp (release LLAMA_TAG) and build llama-server with CUDA for this GPU."""
    import torch
    if os.path.exists(SERVER):
        return
    major, minor = torch.cuda.get_device_capability(0)
    if not os.path.exists(LLAMA_DIR):
        run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
             "https://github.com/ggml-org/llama.cpp", LLAMA_DIR])
    elif not os.path.isdir(f"{LLAMA_DIR}/.git"):
        raise RuntimeError(f"{LLAMA_DIR} exists but is not a llama.cpp checkout")
    env = {**os.environ, "CUDACXX": "/usr/local/cuda/bin/nvcc"}
    # Avoid a direct CUDA driver link, which managed GPU runtimes may not expose to CMake.
    run(["cmake", "-B", "build", "-DGGML_CUDA=ON", "-DGGML_CUDA_NO_VMM=ON",
         f"-DCMAKE_CUDA_ARCHITECTURES={major}{minor}", "-DLLAMA_CURL=OFF"],
        cwd=LLAMA_DIR, env=env)
    run(["cmake", "--build", "build", "--target", "llama-server", "-j", str(os.cpu_count())], cwd=LLAMA_DIR, env=env)
    print(f"llama-server built (llama.cpp {LLAMA_TAG})")


def export(model_id, name, adapter=None, model=None):
    """GGUF q8_0 of model_id; with adapter (local folder or HF repo) or an in-memory merged model: that model.
    Merged weights are saved in bfloat16 (q8_0 is coarser anyway) with the base model's original tokenizer files."""
    from huggingface_hub import snapshot_download
    os.makedirs(GGUF_DIR, exist_ok=True)
    gguf = f"{GGUF_DIR}/{name}.gguf"
    if adapter is None and model is None:
        hf_dir = snapshot_download(model_id)   # original weights, config and tokenizer
    else:
        import torch
        if model is None:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
            model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
        merged_dir = f"{GGUF_DIR}/{name}_hf"
        model.to(torch.bfloat16).save_pretrained(merged_dir)
        tokenizer_dir = snapshot_download(model_id, allow_patterns=TOKENIZER_FILES)   # the original tokenizer files
        for pattern in TOKENIZER_FILES:
            for path in glob.glob(f"{tokenizer_dir}/{pattern}"):
                shutil.copy(path, merged_dir)
        hf_dir = merged_dir
    run([sys.executable, f"{LLAMA_DIR}/convert_hf_to_gguf.py", hf_dir, "--outtype", QUANT, "--outfile", gguf])
    if hf_dir.startswith(GGUF_DIR):
        shutil.rmtree(hf_dir)
    print(f"{name}.gguf: {os.path.getsize(gguf) / 1e9:.1f} GB")
    return gguf


def wait_ready(process, log_path, timeout=900):
    """Block until llama-server answers /health; raise with the end of its log if it exits or times out."""
    start = time.time()
    while time.time() - start < timeout:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited:\n{open(log_path).read()[-2000:]}")
        try:
            if requests.get(f"{URL}/health", timeout=5).status_code == 200:
                return
        except requests.ConnectionError:
            pass
        time.sleep(2)
    raise TimeoutError(f"llama-server not ready after {timeout} s:\n{open(log_path).read()[-2000:]}")


def complete(prompt_ids, temperature, max_tokens, seed):
    """One completion from the running server; prompt as token ids (the chat template already has <bos>)."""
    response = requests.post(f"{URL}/completion", timeout=1800, json={
        "prompt": prompt_ids, "n_predict": max_tokens, "temperature": temperature, "seed": seed,
        "cache_prompt": True})
    response.raise_for_status()
    return response.json()


def generate(gguf, tokenizer, batches, temperature=0.0, max_tokens=1024, n=1, seed=SEED):
    """Serve gguf on all GPUs and generate for every named batch of conversations ({"val": [...], "test": [...]}).
    Temperature 0 is greedy; n samples of a prompt use seeds seed..seed+n-1. Returns {name: generations} in the
    format of llm.generate: outputs (n texts), mean generated tokens, whether any output hit max_tokens."""
    log_path = f"{GGUF_DIR}/server.log"
    command = [SERVER, "-m", gguf, "-ngl", "999", "-np", str(PARALLEL), "-c", str(PARALLEL * CTX_PER_SLOT),
               "--port", str(PORT)]
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(process, log_path)
        results = {}
        for name, conversations in batches.items():
            texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
            jobs = [(tokenizer(text, add_special_tokens=False)["input_ids"], seed + s) for text in texts for s in range(n)]
            with ThreadPoolExecutor(PARALLEL) as pool:
                responses = list(tqdm(pool.map(lambda job: complete(job[0], temperature, max_tokens, job[1]), jobs),
                                      total=len(jobs), desc=name))
            results[name] = [{
                "outputs": [r["content"].strip() for r in group],
                "n_tokens": sum(r["tokens_predicted"] for r in group) / n,
                "truncated": any(r["stop_type"] == "limit" for r in group),
            } for group in (responses[i:i + n] for i in range(0, len(responses), n))]
        return results
    finally:
        process.terminate()
        process.wait()
