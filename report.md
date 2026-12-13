---
title: Homework 4 - Ukrainian Grade-5 Math with Small LLMs
author: Maryna Ohinska
course: Artificial Intelligence · UCU
date: 2026-12-12
---

<!-- Limit: 1-2 pages of text; tables and figures do not count. -->

## Introduction

I make a small open LLM solve Ukrainian grade-5 math word problems (1,526 train and 3,561 test problems, 29 skills) and output the numeric answer. Answers come from `google/gemma-3-4b-it` or MamayLM-4B (Gemma further trained on Ukrainian); the metric is exact match in the canonical format (`1220`, `17.7`, `9/10`). I compare prompting strategies and fine-tuning on one fixed validation split.

## Method

### Data preparation

Code: [01_eda.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/01_eda.ipynb).

Train answers are already canonical (89.5% integers, 8.9% decimals, 1.6% fractions). `D-MUL10` mixes fractions and decimals (`207 : 10` $\rightarrow$ `207/10`), so the format must come from the model; 17% of answers have 4-6 digits, so tool use should help. `steps` are only intermediate numbers, so SFT needs teacher solutions checked against the answer; `typical_errors` (57 misconception types) label errors in the analysis.

![Problems per skill](images/eda_skills.png)

### Validation and protocol

One fixed split for every comparison: 20% of train (306 problems), stratified by skill, seed 42 ([split_train_val](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)); few-shot examples and training data come only from the other 1,220 problems. Prompting experiments run with transformers on Kaggle T4 x2 in float32, greedy unless a strategy samples. The answer is the first number after the last `Відповідь:`.

## Results

| Model | Setup | Val accuracy | No answer | Public LB |
|---|---|---:|---:|---:|
| Gemma-3-4B | CoT baseline | 84.3% | 0% | - |
| MamayLM-4B | CoT baseline | 83.3% | 0% | - |
| Gemma-3-4B | tool use (Python expression) | 88.2% | 2.3% | - |
| MamayLM-4B | self-consistency, 5 samples | 90.8% | 0% | - |
| Gemma-3-4B | CoT + LoRA SFT on Qwen3 solutions | 96.4% | 0% | - |
| MamayLM-4B | Python programs + QLoRA SFT, greedy | 100.0% | 0% | - |
| MamayLM-4B | Python programs + QLoRA SFT, 5-sample vote | 100.0% | 0% | 1.00000 |

### Baseline

Code: [02_baseline.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/02_baseline.ipynb). Ukrainian chain-of-thought prompt ending with `Відповідь: <число>`, greedy, both models.

The models are within 1% but fail on different problems. Errors are arithmetic, not reasoning: 25 of 48 Gemma and 34 of 51 MamayLM errors fall in 7 column and decimal skills (MamayLM drops the carry in `D-ADD`: 18% vs 82%).

![Baseline accuracy per skill](images/baseline_per_skill.png)

### Prompting strategies

Code: [03_prompting.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/03_prompting.ipynb).

Six strategies on the same 306 problems (few-shot from train failed, see Unsuccessful attempts):

| Strategy | Gemma | MamayLM | Tokens per answer (Gemma) |
|---|---:|---:|---:|
| self-consistency | 89.5% | **90.8%** | 5 x 200 |
| tool use | 88.2% | 41.5% | 70 |
| plan-and-solve | 87.3% | 86.3% | 311 |
| CoT (baseline) | 84.3% | 83.3% | 201 |
| zero-shot | 27.8% | 71.2% | 9-30 |

- **Tool use fixes arithmetic, not reasoning:** with one Python expression Gemma reaches 100% on the column and decimal skills at a third of the CoT tokens, but accuracy on `N-DIVTEST` drops by 75%.
- **Self-consistency** fixes 27 (Gemma) / 35 (MamayLM) CoT errors and breaks 11 / 12, at 5x the cost. Any strategy solves 99% of val, against 90.8% for the best single one.

![Prompting strategies, both models](images/prompting_accuracy.png)

### Error analysis

Code: [04_error_analysis.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/04_error_analysis.ipynb).

Each wrong answer gets one category ([error_category](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)), including "equal to a `typical_errors` entry". Only 12-23% of errors are student misconceptions; most are a wrong procedure (decimals aligned as integers in `D-SUB`). Self-consistency removes random slips but not format errors (`207 : 10` $\rightarrow$ `20.7`), because all samples make the same format choice.

![Error categories](images/errors_by_category.png)

### Fine-tuning

Code: [05_teacher_data.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06_sft_lora.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb).

[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) solved each of the 1,220 train-part problems twice; a solution is kept only if its answer equals the train answer. LoRA SFT ([TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft)) of Gemma-3-4B on these solutions (r 16, 2 epochs, lr 1e-4, float32, one A100, 22 min). Adapter and model card: [mohinska/gemma-3-4b-it-ua-grade5-math-lora](https://huggingface.co/mohinska/gemma-3-4b-it-ua-grade5-math-lora).

**SFT beats every prompting setup: 96.4% vs 90.8%** for the best one and 84.3% for the same prompt without training. `D-MUL10` did not move (58%): the model still writes `20.7` for `207 : 10`.

![SFT vs best prompting per skill](images/sft_cot_gemma_per_skill.png)

### Fine-tuning on Python programs

Code: [08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

The final model writes a short explanation and a Python program that stores the result in `answer`; [sandbox.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/sandbox.py) runs it in a separate process (exact `Fraction` arithmetic, 5 s timeout). The answer format follows the statement: a decimal if it contains a decimal number, else an integer or `a/b`. A program can count or round, which one expression cannot.

Qwen3 writes 4 programs per train-part problem, and one is kept if it gives the train answer: 2,425 programs for 1,211 of 1,220 problems. It also writes 3 new problems per train problem (copies of train, val and test removed); an answer is accepted if at least 3 of 4 programs and an independent CoT solution agree: 5,278 programs for 2,639 problems. MamayLM-4B is trained on these 7,703 examples with QLoRA (4-bit base, r 16, 2 epochs, lr 2e-4; 131 min on one L4), merged, exported to GGUF q8_0 and run with llama.cpp ([llamacpp.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llamacpp.py)): greedy, or the majority of 5 samples.

**Result:** 306 of 306 on val with greedy and with the vote, against 96.4% for the SFT above in the same setup (11 fixed, none broken); no answer is missing on val or test. The vote is taken because it ties greedy and differs from it on 5 of 3,561 test rows. Adapter: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program).

### Bonus

Code: [05](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb), [07_grpo.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/07_grpo.ipynb), [08](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

- **Distillation from Qwen3:** its solutions (05) and programs (08) are kept only if they give the train answer; SFT on them raises accuracy from 84.3% to 96.4% (06).
- **GRPO** (07): LoRA on Gemma-3-4B with an exact-match reward (100 steps, 400 problems, 4 samples each) did not help: val 83.0% before and 83.3% after (25 fixed, 24 broken), and the reward did not rise (about 90% at step 5, about 83% at step 100). Likely reason (not tested): most groups are all correct, so there is little to reinforce. Not in the final model.
- **Synthetic data with a measured effect** (08): the same recipe on the teacher programs only gives 99.3% with greedy decoding (304 of 306) and 100.0% with the vote; with the synthetic programs both give 100.0%. One run, one seed, so the difference of 2 problems may be noise.

![GRPO training reward](images/grpo_cot_gemma_reward.png)

### Unsuccessful attempts

- **vLLM on Kaggle T4:** no float16 for Gemma 3, and its float32 attention kernel needs more shared memory than T4 has; I use transformers and llama.cpp.
- **Few-shot from train** (Gemma 9.2%, MamayLM 33.0%): the examples looked like the real problem, so the models wrote and solved a problem of their own.
- **One-expression tool use on MamayLM** (41.5%): 56% of outputs were multi-line programs my evaluator does not run; hence full programs in the final model.

## Final model and reproducibility

**Final model:** MamayLM-4B + LoRA adapter trained on teacher and synthetic Python programs ([08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb)); adapter and model card: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program). Inference: llama.cpp GGUF q8_0, 5-sample vote.

| Selected submission | Notebook | Val | Public LB | Private LB |
|---|---|---:|---:|---:|
| 1. MamayLM-4B, QLoRA on teacher + synthetic Python programs, 5-sample vote | 08 | 100.0% | 1.00000 | 1.00000 |

Run: notebooks `02`-`08` on Kaggle (GPU T4, Internet on, competition data attached, `HF_TOKEN` in Secrets) in numeric order with `FINAL = True`; the first cell clones this repository. `06` and `08` also run on Colab (A100 or L4). `01_eda` runs locally. Seed 42. Details and file tree: [README](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/README.md).

## Conclusion

Changing the output from chain-of-thought to a short Python program run in a sandbox was the largest step: CoT 83-84% on val, tool use 88.2%, SFT on verified Qwen3 solutions 96.4%, SFT on verified programs 100.0% (306 of 306) and 1.00000 on the public and private leaderboards. Synthetic problems helped little and GRPO did not help. The main limit is that val is saturated, so it cannot rank the final variants.

AI usage: Claude used for writing code in `src/` and the notebooks.

## References

[Gemma 3](https://arxiv.org/abs/2503.19786),
[MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0),
[Chain-of-thought](https://arxiv.org/abs/2201.11903),
[Transformers](https://arxiv.org/abs/1910.03771),
[Few-shot prompting](https://arxiv.org/abs/2005.14165),
[Plan-and-Solve](https://arxiv.org/abs/2305.04091),
[Program-aided LM](https://arxiv.org/abs/2211.10435),
[Program of Thoughts](https://arxiv.org/abs/2211.12588),
[Self-consistency](https://arxiv.org/abs/2203.11171),
[Qwen3](https://arxiv.org/abs/2505.09388),
[Rejection-sampling fine-tuning](https://arxiv.org/abs/2308.01825),
[LoRA](https://arxiv.org/abs/2106.09685),
[QLoRA](https://arxiv.org/abs/2305.14314),
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes),
[llama.cpp](https://github.com/ggml-org/llama.cpp),
[TRL](https://github.com/huggingface/trl),
[PEFT](https://github.com/huggingface/peft)
