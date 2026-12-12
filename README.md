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
| 8. Submission | the setup chosen on val (model, strategy, optional adapter): val check, test predictions, answer normalization, format checks | [`08_submission`](notebooks/08_submission.ipynb) |
| 9. Synthetic data (bonus) | Qwen3 writes new problems from train-part examples; answer from its executed expression, kept if its CoT solution agrees; SFT v2 (teacher + synthetic) vs SFT v1 on val | [`09_synthetic_sft`](notebooks/09_synthetic_sft.ipynb) |
| 10. SFT on programs | Qwen3 writes tool-use solutions (one Python expression) for the train part, kept if the executed expression equals the answer; LoRA SFT with the tool prompt vs base tool use and SFT v1 | [`10_sft_tool`](notebooks/10_sft_tool.ipynb) |

## Repository

```
notebooks/        one notebook per step above (run on Kaggle, in numeric order)
src/common.py     data loading, fixed validation split, answer normalization, submission checks
src/llm.py        model loading and batched generation (transformers)
src/prompts.py    prompt templates, few-shot selection, answer extraction, executing model-written code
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
