---
title: Homework 4 - Ukrainian Grade-5 Math with Small LLMs
author: Maryna Ohinska
course: Artificial Intelligence · UCU
date: 2026-12-12
---

<!-- Limit: 1-2 pages of text; tables and figures do not count. -->

## Introduction

We make a small open LLM solve Ukrainian grade-5 math word problems and output the numeric answer. The data has 1,526 train and 3,561 test problems in 29 skills, from multi-digit arithmetic and fractions to units, percentages and two-step word problems. Answers come from `google/gemma-3-4b-it` or MamayLM-4B (the same model further trained on Ukrainian); the metric is exact-match accuracy in the canonical format (`1220`, `17.7`, `9/10`).

We compare prompting strategies for both models and fine-tuning on one fixed validation split.

## Method

### Data preparation

Code: [01_eda.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/01_eda.ipynb).

All train answers are already canonical (89.5% integers, 8.9% decimals, 1.6% fractions); test has the same skill shares as train. Findings and decisions:

- `D-MUL10`: an integer divided by 10/100/1000 gives a fraction (`207 : 10` $\rightarrow$ `207/10`), a decimal gives a decimal, so the format has to come from the model.
- `F-REDUCE`/`F-MIXED` ask for one part of the result (numerator, whole part): a known error type.
- 17% of answers have 4-6 digits and column arithmetic is 16% of test, so tool use should help.
- `steps` are only intermediate values, so SFT needs teacher solutions checked against the answer; `typical_errors` (57 misconception types) label errors in the analysis.

![Problems per skill](images/eda_skills.png)

### Validation and protocol

One fixed split for every comparison: 20% of train (306 problems), stratified by skill, seed 42 ([split_train_val](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)). Few-shot examples and training data come only from the other 1,220 problems. Prompting experiments (02-06) generate with transformers on Kaggle T4 x2 in float32, greedy unless a strategy samples ([llm.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llm.py)). The answer is the first number after the last `Відповідь:`, else the last number; [normalize_answer](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py) only rewrites its format.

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

Code: [02_baseline.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/02_baseline.ipynb). The reference setup from the task: Ukrainian chain-of-thought prompt ending with `Відповідь: <число>`, greedy, both models.

The two models are within 1 point but fail on different problems (17% are solved by exactly one). Errors are arithmetic, not reasoning: 25 of 48 Gemma errors and 34 of 51 MamayLM errors fall in 7 column and decimal arithmetic skills. MamayLM drops the carry in decimal addition (`D-ADD` 18% vs 82%); Gemma often gets the right value in the wrong format (`207 : 10` $\rightarrow$ `20.7`).

![Baseline accuracy per skill](images/baseline_per_skill.png)

### Prompting strategies

Code: [03_prompting.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/03_prompting.ipynb).

Six strategies on the same 306 problems: zero-shot, CoT, plan-and-solve, few-shot from train (failed, see Unsuccessful attempts), tool use, self-consistency (5 samples at temperature 0.7, majority vote).

| Strategy | Gemma | MamayLM | Tokens per answer (Gemma) |
|---|---:|---:|---:|
| self-consistency | 89.5% | **90.8%** | 5 x 200 |
| tool use | 88.2% | 41.5% | 70 |
| plan-and-solve | 87.3% | 86.3% | 311 |
| CoT (baseline) | 84.3% | 83.3% | 201 |
| zero-shot | 27.8% | 71.2% | 9-30 |

- **Tool use fixes arithmetic, not reasoning.** With Gemma writing one Python expression, the column and decimal skills reach 100% at a third of the CoT tokens, but it fails where the answer is not one formula (accuracy on `N-DIVTEST` drops by 75% and on `F-MIXED` by 57%).
- **Self-consistency** fixes 27 (Gemma) / 35 (MamayLM) CoT errors and breaks 11 / 12, at 5x the cost.
- **The strategies fail on different problems:** any strategy solves 99% of val, against 90.8% for the best single one.

![Prompting strategies, both models](images/prompting_accuracy.png)

### Error analysis

Code: [04_error_analysis.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/04_error_analysis.ipynb).

Every wrong answer gets one category ([error_category](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)): no answer, truncated, wrong format, equal to a `typical_errors` entry, decimal point shifted, arithmetic slip, other.

- Only 12-23% of the errors are student misconceptions (most often a common divisor instead of a multiple in `N-LCM`, cut-off digits in `N-ROUND`); most others are a wrong procedure, such as decimals aligned as integers in `D-SUB` (`17,12 - 1,4` $\rightarrow$ `169.8`).
- Self-consistency removes random slips but not format errors, because all samples make the same format choice (`207 : 10` $\rightarrow$ `20.7`, `16 т 3 ц` $\rightarrow$ `1603`).

![Error categories](images/errors_by_category.png)

### Fine-tuning

Code: [05_teacher_data.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06_sft_lora.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb).

Teacher data: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) solved each of the 1,220 train-part problems twice (the students' CoT prompt, temperature 0.7); a solution is kept only if its answer equals the train answer, and its last line is rewritten to the canonical answer.

LoRA SFT ([TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft)) of Gemma-3-4B on these solutions with the CoT prompt of 02: r 16, alpha 32, attention and MLP of the language model, 2 epochs, batch 16, lr 1e-4 cosine, loss on the solution only, float32 on one A100 (Colab), 22 min. Adapter and model card: [mohinska/gemma-3-4b-it-ua-grade5-math-lora](https://huggingface.co/mohinska/gemma-3-4b-it-ua-grade5-math-lora).

- **SFT beats every prompting setup: 96.4% vs 90.8%** for the best one (MamayLM self-consistency, 5x the tokens) and 84.3% for the same prompt without training (42 problems fixed, 5 broken).
- **`D-MUL10` did not move (58%):** the model still writes `20.7` for `207 : 10`; this is the weakest skill and the one where Gemma tool use reaches 100%.

![SFT vs best prompting per skill](images/sft_cot_gemma_per_skill.png)

### Fine-tuning on Python programs

Code: [08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

The final model writes a short explanation and a Python program that stores the result in `answer`; [sandbox.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/sandbox.py) runs it in a separate process (exact `Fraction` arithmetic, `math`, 5 s timeout, memory limit). The answer format follows the statement: a decimal if the statement has a decimal number, else an integer or `a/b` (writing the train answers as programs reproduces all 1,526). A program can count or round, which one expression cannot. The recipe follows the idea of the [classmate model card](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth); the code, prompts and weights are our own.

- **Teacher programs.** Qwen3 writes 4 programs per train-part problem (temperature 0.7); one is kept if it runs to the train answer (at most 2 per problem). 1,211 of 1,220 problems are solved (7 of the remaining 9 with the answer shown to the teacher only): 2,425 programs.
- **Synthetic problems.** Qwen3 writes 3 new problems per train-part problem; copies of train, val or test statements are removed, and an answer is accepted if at least 3 of 4 teacher programs and an independent CoT solution agree: 2,639 of 2,928 new problems, 5,278 programs.
- **Student.** MamayLM-4B with QLoRA (4-bit NF4 base, LoRA r 16, alpha 16, [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) + TRL + PEFT), 2 epochs, batch 16, lr 2e-4 cosine, loss on the program only, 7,703 examples, 964 steps, 131 min on one L4 (Colab).
- **Inference.** Merged, GGUF q8_0, llama.cpp ([llamacpp.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llamacpp.py)); greedy or 5-sample majority vote, chosen on val.
- **Result.** Val 306 of 306 with greedy and with the vote (every skill 100%) against 96.4% for SFT v1 in the same llama.cpp setup (11 fixed, none broken); no answer is missing on val or test. The vote is taken because it ties greedy; it differs from greedy on 5 of 3,561 test rows. Adapter: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program).

### Bonus

Code: [05](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb), [07_grpo.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/07_grpo.ipynb), [08](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

- **Distillation from Qwen3.** Qwen3-4B-Instruct is the teacher; its solutions (05) and programs (08) are kept only if they give the train answer. SFT on them raises accuracy from 84.3% to 96.4% with the same student prompt (06).
- **GRPO** (07): LoRA on Gemma-3-4B with a reward of 1 for an exact match (100 steps, 400 train problems, 4 samples each). It did not help: val 83.0% before and 83.3% after (25 problems fixed, 24 broken), and the reward did not rise (about 90% at step 5, about 83% at step 100). Likely reasons (not tested): most groups of 4 samples are all correct and weak skills fail the same way in every sample. Not in the final model.
- **Synthetic data with a measured effect** (08): the same recipe on the teacher programs only gives 99.3% on val with greedy decoding (304 of 306) and 100.0% with the vote; with the synthetic programs both give 100.0%. The synthetic data raises greedy accuracy from 99.3% to 100.0% (2 problems) and does not change the vote; one run, one seed, so the difference may be noise.

![GRPO training reward](images/grpo_cot_gemma_reward.png)

### Unsuccessful attempts

- **vLLM on Kaggle T4:** no float16 for Gemma 3, and in float32 its attention kernel needs more shared memory than T4 has; we generate with transformers and llama.cpp.
- **Few-shot from train** (Gemma 9.2%, MamayLM 33.0%): the examples looked like the real problem, so the models wrote and solved a problem of their own.
- **One-expression tool use on MamayLM** (41.5%): 56% of its outputs were multi-line programs that our evaluator does not run; this is why the final model writes full programs.

## Final model and reproducibility

**Final model:** MamayLM-4B + LoRA adapter trained on verified teacher and synthetic Python programs ([08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb)); adapter and model card: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program). Inference: llama.cpp GGUF q8_0, 5-sample vote (it ties greedy on val, 306 of 306).

| Selected submission | Notebook | Val | Public LB | Private LB |
|---|---|---:|---:|---:|
| 1. MamayLM-4B, QLoRA on teacher + synthetic Python programs, 5-sample vote | 08 | 100.0% | 1.00000 | 1.00000 |

Only this submission was made; it is the one selected.

Run: notebooks `02`-`08` run on Kaggle (GPU T4, Internet on, competition data attached, `HF_TOKEN` in Secrets) in numeric order with `FINAL = True`; the first cell clones this repository and `04` and later attach the outputs of earlier notebooks. `06` and `08` also run on Colab (A100 or L4; `HF_TOKEN` and `KAGGLE_API_TOKEN` in Colab Secrets). `01_eda` runs locally (`pip install -r requirements.txt`, data in `data/`). Seed 42. The file tree is in the [README](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/README.md).

## Conclusion

Changing the output from chain-of-thought to a short Python program run in a sandbox was the largest step: CoT 83-84% on val, tool use with one expression 88.2%, SFT on verified Qwen3 solutions 96.4%, SFT on verified programs (teacher + synthetic) 100.0% (306 of 306) and 1.00000 on the public and private leaderboards. Synthetic problems helped little (greedy 99.3% to 100.0%, no change with the vote) and GRPO did not help. The main limit is that val is saturated, so it cannot rank the final variants.

AI usage: Claude Code (Anthropic) helped write and debug the code in `src/` and the notebooks and edit this report. It did not produce training problems, solutions or answers; all of those come from Qwen3 (teacher) and the models above, and every solution is checked against the train answer. I ran all experiments and checked the results.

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
[PoT + synthetic-data recipe (classmate model card)](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth),
[TRL](https://github.com/huggingface/trl),
[PEFT](https://github.com/huggingface/peft)
