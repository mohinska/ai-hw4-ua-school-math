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

<!-- TODO: data overview, fixed validation split (size, seed, stratified by skill), answer normalization. -->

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

```bash
pip install -r requirements.txt
```

## Conclusion

<!-- TODO: main findings. -->

## Appendix

### Accuracy per skill

| Skill | Gemma-3-4B | MamayLM-4B | Fine-tuned |
|---|---:|---:|---:|
| | | | |

<!-- ![Accuracy per skill](images/per_skill.png) -->
