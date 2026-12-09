---
title: Homework 4 -- Ukrainian Grade-5 Math with Small LLMs
author: Maryna Ohinska
course: Artificial Intelligence · UCU
date: 2026-12-12
---

<!-- Limit: 1-2 pages of text. Tables and figures go to the Appendix. -->

## Introduction

<!-- TODO: task, models, metric, best validation and leaderboard result. -->

## Data and validation

**Data.** 1,526 train problems in 29 skills (15–60 per skill) and 3,561 test problems with the same skill shares. Statements are short (median 7 words, max 189 characters). Answers: 89.5% integers, 8.9% decimals, 1.6% fractions, none negative ([`01_eda`](notebooks/01_eda.ipynb)).

**Validation.** One fixed split for all experiments: 20% of `train.csv` (306 problems), stratified by skill, seed 42 (`common.split_train_val`). The smallest skills (`G-AREA`, `G-PERIM`) have only 3 val problems, so per-skill accuracy is always reported with its size.

**Answer normalization.** `common.normalize_answer` only rewrites the format of the number the model gave: comma to dot, no spaces, no trailing zeros, fractions reduced to lowest terms. It never changes the type (a decimal stays a decimal). It leaves all 1,526 train answers unchanged.

**Findings that shaped the method:**

- The answer type follows the numbers in the problem: in `D-MUL10` an integer divided by 10/100/1000 gives a fraction (`207 : 10` → `207/10`), a decimal gives a decimal. The prompt states this rule; code does not convert types.
- `F-REDUCE` and `F-MIXED` ask for one part of a fraction (numerator, whole part), so the prompt asks to answer exactly what is asked.
- 17% of answers have 4–6 digits and column-arithmetic skills are 16% of test, which motivates tool use.
- `steps` hold only intermediate values (48% of problems), not solutions, so SFT needs teacher solutions. `typical_errors` (1–2 per problem, 57 misconception types, never equal to the answer) are ready rejected answers for DPO. Hints exist only in train and cannot be used at inference.

## Prompting

<!-- TODO: both models on the same val split; at least 3 strategies (e.g. zero-shot, CoT, few-shot, self-consistency, tool use); decoding settings. -->

| Strategy | Gemma-3-4B | MamayLM-4B |
|---|---:|---:|
| | | |
| | | |
| | | |

### Error analysis

<!-- TODO: weakest skills (per-skill table in Appendix), typical errors, examples. -->

## Fine-tuning

<!-- TODO: training data (teacher, verification, size), method (LoRA SFT / DPO), hyperparameters, compute; comparison with the best prompting result on the same split. -->

| Model | Val accuracy |
|---|---:|
| Best prompting | |
| Fine-tuned | |

Hugging Face: <!-- TODO: link to the model with its model card -->

## Bonus

<!-- TODO: distillation / GRPO / synthetic data, and the measured effect on validation accuracy. -->

## Failed attempts

<!-- TODO: what did not work and why. -->

## Final model

<!-- TODO: final pipeline, selected Kaggle submissions, public LB score. -->

| Submission | Val accuracy | Public LB |
|---|---:|---:|
| | | |
| | | |

## How to run

<!-- TODO: environment, notebook order, where the data goes, how to reproduce the final submission. -->

```
notebooks/
  01_eda.ipynb             data overview (local)
  02_baseline.ipynb        Gemma-3-4B and MamayLM-4B, CoT baseline on the val split (Kaggle GPU)
  03_prompting.ipynb       prompting strategies, both models (Kaggle GPU)
  04_error_analysis.ipynb  per-skill accuracy, typical errors (Kaggle CPU)
  05_teacher_data.ipynb    Qwen3 solutions for the train part, checked against the answer (Kaggle GPU)
  06_sft_lora.ipynb        LoRA SFT vs best prompting (Kaggle GPU)
  07_bonus.ipynb           bonus experiments (Kaggle GPU)
  08_submission.ipynb      final model on test, submission checks (Kaggle GPU)
src/
  common.py                data loading, fixed val split, answer normalization, submission checks
  llm.py                   model loading and batched generation (vLLM)
  prompts.py               prompt templates, few-shot selection, answer extraction, executing model-written code
  train.py                 fine-tuning data and training helpers
images/                    figures for the report
requirements.txt           packages
```

Notebooks run on Kaggle with the competition data attached; each one clones this repo and imports from `src/`. Run them in numeric order; `04` and later attach the outputs of earlier notebooks as Kaggle input.

Local environment (data analysis, `src/` self-check; GPU packages install only on Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/common.py
```

## Conclusion

<!-- TODO: main findings. -->

## Appendix

### Data

![Problems per skill](images/eda_skills.png)

### Accuracy per skill

| Skill | Gemma-3-4B | MamayLM-4B | Fine-tuned |
|---|---:|---:|---:|
| | | | |

<!-- ![Accuracy per skill](images/per_skill.png) -->
