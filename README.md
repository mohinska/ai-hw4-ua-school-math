# Ukrainian Grade-5 Math with Small LLMs

Homework 4 of the "Artificial Intelligence" course at UCU: make a small open language model (Gemma-3-4B / MamayLM-4B) solve grade-5 math word problems in Ukrainian and predict the numeric answer.

## Task

- **Data:** text-only grade-5 math problems in Ukrainian (Kmit Math 5, CC BY 4.0): arithmetic with natural numbers, decimals and fractions, divisibility, GCD / LCM, rounding, equations, units, geometry, percentages, averages, one- and two-step word problems. 29 skills, the same in train and test.
- **Models:** answers must come from `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` (base or fine-tuned). Other open models (e.g. Qwen3) only as teachers for training data.
- **Metric:** accuracy, exact match after canonical formatting (public LB: 30% of test, private: 70%).
- **Answer format:** integer without separators (`1220`), decimal with a dot and no trailing zeros (`3.5`), fraction `a/b` in lowest terms (`9/10`).
- **Rules:** the model solves the problem (tool use is allowed: the model writes an expression or code that we execute), no hand-written solvers, no proprietary LLMs, no external copies of the data, no tuning on test.

## Author

| | Name | GitHub |
|:-:|---|---|
| <img src="https://github.com/mohinska.png?size=80" width="48" alt="mohinska"/> | Maryna Ohinska | [@mohinska](https://github.com/mohinska) |

## Data

| Split | Problems | Answers |
|---|---:|---|
| train | 1,526 | yes, plus `steps`, `hints`, `typical_errors` |
| test | 3,561 | no |

All comparisons use one fixed validation split from `train.csv`, stratified by skill.

## Plan

| Step | What | Notebook |
|---|---|---|
| 1. EDA | skills and their sizes, answer types (integer / decimal / fraction), statement lengths, `steps`, `hints` and `typical_errors`, examples | [`01_eda`](notebooks/01_eda.ipynb) |
| 2. Baseline | Gemma-3-4B and MamayLM-4B with a Ukrainian chain-of-thought prompt on the fixed val split, answer parsing and normalization | [`02_baseline`](notebooks/02_baseline.ipynb) |
| 3. Prompting | zero-shot, CoT, few-shot from train, plan-then-solve, self-consistency, tool use (model writes a Python expression that we execute), both models | [`03_prompting`](notebooks/03_prompting.ipynb) |
| 4. Error analysis | accuracy per skill, typical errors, overlap with `typical_errors` | [`04_error_analysis`](notebooks/04_error_analysis.ipynb) |
| 5. Teacher data | Qwen3 solutions for train problems, kept only if the final answer matches | [`05_teacher_data`](notebooks/05_teacher_data.ipynb) |
| 6. Fine-tuning | LoRA SFT (TRL + PEFT, float32) on verified teacher solutions vs the best prompting result; adapter and model card on Hugging Face | [`06_sft_lora`](notebooks/06_sft_lora.ipynb) |
| 7. GRPO (bonus) | reinforcement learning on the model's own attempts: reward 1 if the answer exactly matches the train answer, LoRA (TRL `GRPOTrainer`), compared with the base model on the fixed validation split using the same llama.cpp q8_0 inference | [`07_grpo`](notebooks/07_grpo.ipynb) |
| 8. SFT on Python programs | MamayLM-4B: the teacher writes a Python program (`answer = ...`) per train-part problem, run by `src/sandbox.py`, kept if it equals the answer; plus synthetic problems from Qwen3 (answer = agreement of 3 of 4 programs and an independent CoT); LoRA SFT; greedy and a 5-sample vote on val and test (counting and roots, which one expression cannot do) | [`08_sft_program`](notebooks/08_sft_program.ipynb) |

## Bonus tasks

| Bonus | Where | Status |
|---|---|---|
| Distillation from Qwen3 | [`05_teacher_data`](notebooks/05_teacher_data.ipynb) (Qwen3 solutions checked against the answer), [`06_sft_lora`](notebooks/06_sft_lora.ipynb) (SFT of Gemma on them); the same teacher writes the programs in [`08_sft_program`](notebooks/08_sft_program.ipynb) | done, described in the report |
| GRPO on verifiable answers | [`07_grpo`](notebooks/07_grpo.ipynb) | done: no gain on val (83.0% base, 83.3% GRPO), described in the report |
| Synthetic data with a measured validation effect | the last stage of [`08_sft_program`](notebooks/08_sft_program.ipynb): Qwen3 writes new problems, kept by agreement of programs and an independent CoT; the section "Effect of the synthetic data" trains the same recipe on the teacher programs only and compares both on val | done: teacher programs only 99.3% (greedy) and 100.0% (vote), with synthetic 100.0% for both, described in the report |

## Repository

```
notebooks/        one notebook per step above (Kaggle GPU in numeric order; 06 and 08 also on Colab)
src/common.py     data loading, fixed validation split, answer normalization, submission checks
src/llm.py        model loading and batched generation (transformers)
src/prompts.py    prompt templates, few-shot selection, answer extraction, executing model-written code
src/sandbox.py     runs one model-written Python program in its own process (exact numbers, limits)
src/llamacpp.py   llama.cpp inference (GGUF q8_0, llama-server)
src/train.py      fine-tuning data and training helpers
images/           figures used in the report
report.md         the report; index.html renders it as a site
requirements.txt  packages
```

To view the report as a site locally:

```bash
python -m http.server 8000
```

Open http://localhost:8000.
