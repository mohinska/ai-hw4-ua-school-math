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

All train answers are already canonical: 89.5% integers, 8.9% decimals, 1.6% fractions, none negative. Test has the same skill shares as train.

Findings and decisions:

- In `D-MUL10` an integer divided by 10/100/1000 gives a fraction (`207 : 10` $\rightarrow$ `207/10`), a decimal gives a decimal $\rightarrow$ few-shot examples of the same skill show the format; code never converts one type into another.
- `F-REDUCE` and `F-MIXED` ask for the numerator or the whole part, not the fraction $\rightarrow$ the prompt asks to answer exactly what is asked.
- 17% of answers have 4-6 digits and column-arithmetic skills are 16% of test $\rightarrow$ tool use: the model writes a Python expression that we execute.
- `steps` are only intermediate values, in 48% of problems $\rightarrow$ SFT needs teacher solutions checked against the answer.
- `typical_errors` (1-2 per problem, 57 misconception types) are canonical and never equal to the answer $\rightarrow$ rejected answers for DPO and labels for error analysis. Hints exist only in train, so they cannot be used at inference.

![Problems per skill](images/eda_skills.png)

### Validation

One fixed split for every comparison: 20% of train (306 problems), stratified by skill, seed 42 ([split_train_val](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)). The smallest skills have 3 val problems, so per-skill accuracy is always shown with its size. Few-shot examples and training data come only from the other 1,220 problems.

### Protocol

Generation with Hugging Face transformers on Kaggle T4 x2 in float32, batches of 16 (Gemma 3 overflows in float16 and T4 has no bfloat16; vLLM's float32 attention kernel needs more shared memory than T4 has), greedy decoding unless a strategy needs sampling ([llm.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llm.py)). The answer is the first number after the last `Відповідь:` in the output, else the last number ([extract_answer](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/prompts.py)); [normalize_answer](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py) only rewrites its format (comma to dot, no spaces or trailing zeros, fractions in lowest terms). Each experiment changes one thing against the baseline on the same split.

## Results

| Model | Setup | Val accuracy | No answer | Public LB |
|---|---|---:|---:|---:|
| Gemma-3-4B | CoT baseline | 84.3% | 0% | - |
| MamayLM-4B | CoT baseline | 83.3% | 0% | - |

### Baseline

Code: [02_baseline.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/02_baseline.ipynb). The reference setup from the task: Ukrainian chain-of-thought prompt ending with `Відповідь: <число>`, greedy, both models.

The two models are within 1 point (3 problems), but fail on different problems: 17% are solved by exactly one of them. Errors are arithmetic, not reasoning: 25 of 48 Gemma errors and 34 of 51 MamayLM errors fall in 7 column and decimal arithmetic skills, while 13 skills are solved fully. MamayLM drops the carry in decimal addition (`D-ADD` 18% vs 82%; `2,8 + 9,5` $\rightarrow$ `11,3`). Gemma often gets the right value in the wrong format (`207 : 10` $\rightarrow$ `20.7` instead of `207/10`). This motivates tool use and same-skill few-shot examples in the next step.

![Baseline accuracy per skill](images/baseline_per_skill.png)

### Prompting strategies

Code: [03_prompting.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/03_prompting.ipynb).

<!-- TODO after the Kaggle run: zero-shot, CoT, plan-and-solve, few-shot from train, tool use, self-consistency; both models; table + findings. -->

### Error analysis

Code: [04_error_analysis.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/04_error_analysis.ipynb).

<!-- TODO: weakest skills, overlap of model errors with typical_errors, failure examples. -->

### Fine-tuning

Code: [05_teacher_data.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06_sft_lora.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb).

<!-- TODO: teacher, verification, data size, LoRA setup, compute; comparison with the best prompting result; Hugging Face link with model card. -->

### Bonus

Code: [07_grpo.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/07_grpo.ipynb).

<!-- TODO: distillation / GRPO / synthetic data and the measured effect on val accuracy. -->

Unsuccessful attempts: vLLM could not run Gemma 3 on Kaggle T4: it refuses float16 for this model, and in float32 its Triton attention kernel needs 80 KB of shared memory for head size 256 while T4 has 64 KB. We generate with transformers instead (slower, but no custom kernels). <!-- TODO: more -->

## Final model and reproducibility

<!-- TODO: final model, selected submissions with val / public / private scores. -->

Run: notebooks `02`-`08` run on Kaggle (GPU T4, Internet on, competition data attached, `HF_TOKEN` in Secrets); the first cell clones this repository and imports `src/`. Run them in numeric order with `FINAL = True`; `04` and later attach the outputs of earlier notebooks. `01_eda` runs locally: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, data via [download_data.sh](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/download_data.sh). Seed 42.

```
notebooks/
  01_eda.ipynb             data overview (local)
  02_baseline.ipynb        Gemma-3-4B and MamayLM-4B, CoT baseline (Kaggle GPU)
  03_prompting.ipynb       prompting strategies, both models (Kaggle GPU)
  04_error_analysis.ipynb  per-skill accuracy, typical errors (Kaggle CPU)
  05_teacher_data.ipynb    Qwen3 solutions for the train part, checked against the answer (Kaggle GPU)
  06_sft_lora.ipynb        LoRA SFT vs best prompting (Kaggle GPU)
  07_grpo.ipynb            GRPO on verifiable answers (Kaggle GPU)
  08_submission.ipynb      final model on test, submission checks (Kaggle GPU)
src/
  common.py                data loading, fixed val split, answer normalization, submission checks
  llm.py                   model loading and batched generation (transformers)
  prompts.py               prompt templates, answer extraction, executing model-written code
  train.py                 fine-tuning data and training helpers
```

## Conclusion

<!-- TODO: main findings. -->

AI usage: AI (Claude) helped write and debug code; it did not generate, label or solve any data, prompts or few-shot examples. Experiment choices, interpretation and text are ours.

## References

[Gemma 3](https://arxiv.org/abs/2503.19786),
[MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0),
[Chain-of-thought](https://arxiv.org/abs/2201.11903),
[Transformers](https://arxiv.org/abs/1910.03771),
[Few-shot prompting](https://arxiv.org/abs/2005.14165),
[Plan-and-Solve](https://arxiv.org/abs/2305.04091),
[Program-aided LM](https://arxiv.org/abs/2211.10435),
[Self-consistency](https://arxiv.org/abs/2203.11171)
