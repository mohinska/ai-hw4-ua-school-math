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

- In `D-MUL10` an integer divided by 10/100/1000 gives a fraction (`207 : 10` $\rightarrow$ `207/10`), a decimal gives a decimal $\rightarrow$ the format has to come from the model: tool use keeps an integer division as a fraction, SFT solutions end with the canonical answer; code never converts one type into another.
- `F-REDUCE` and `F-MIXED` ask for one part of the result (numerator, denominator, whole part, the largest number to reduce by), not the fraction $\rightarrow$ a known error type to check: with CoT, `F-REDUCE` is 82% (Gemma) / 55% (MamayLM), e.g. `12/48` reduced to `1/4` when the question asks for 12.
- 17% of answers have 4-6 digits and column-arithmetic skills are 16% of test $\rightarrow$ tool use: the model writes a Python expression that we execute.
- `steps` are only intermediate values, in 48% of problems $\rightarrow$ SFT needs teacher solutions checked against the answer.
- `typical_errors` (1-2 per problem, 57 misconception types) are canonical and never equal to the answer $\rightarrow$ labels for error analysis: a wrong answer equal to a typical error is a known misconception. Hints exist only in train, so they cannot be used at inference.

![Problems per skill](images/eda_skills.png)

### Validation

One fixed split for every comparison: 20% of train (306 problems), stratified by skill, seed 42 ([split_train_val](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)). The smallest skills have 3 val problems, so per-skill accuracy is always shown with its size. Few-shot examples and training data come only from the other 1,220 problems.

### Protocol

Prompting experiments (02-06): generation with Hugging Face transformers on Kaggle T4 x2 in float32, batches of 16 (Gemma 3 overflows in float16 and T4 has no bfloat16; vLLM's float32 attention kernel needs more shared memory than T4 has), greedy decoding unless a strategy needs sampling ([llm.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llm.py)). The answer is the first number after the last `Відповідь:` in the output, else the last number ([extract_answer](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/prompts.py)); [normalize_answer](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py) only rewrites its format (comma to dot, no spaces or trailing zeros, fractions in lowest terms). Each experiment changes one thing against the baseline on the same split.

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

The two models are within 1 point (3 problems), but fail on different problems: 17% are solved by exactly one of them. Errors are arithmetic, not reasoning: 25 of 48 Gemma errors and 34 of 51 MamayLM errors fall in 7 column and decimal arithmetic skills, while 13 skills are solved fully. MamayLM drops the carry in decimal addition (`D-ADD` 18% vs 82%; `2,8 + 9,5` $\rightarrow$ `11,3`). Gemma often gets the right value in the wrong format (`207 : 10` $\rightarrow$ `20.7` instead of `207/10`). This motivates tool use and same-skill few-shot examples in the next step.

![Baseline accuracy per skill](images/baseline_per_skill.png)

### Prompting strategies

Code: [03_prompting.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/03_prompting.ipynb).

Six strategies on the same 306 problems: zero-shot, CoT, plan-and-solve, few-shot from train, tool use, self-consistency (5 samples at temperature 0.7, majority vote).

| Strategy | Gemma | MamayLM | Tokens per answer (Gemma) |
|---|---:|---:|---:|
| self-consistency | 89.5% | **90.8%** | 5 x 200 |
| tool use | 88.2% | 41.5% | 70 |
| plan-and-solve | 87.3% | 86.3% | 311 |
| CoT (baseline) | 84.3% | 83.3% | 201 |
| zero-shot | 27.8% | 71.2% | 9-30 |

- **Tool use fixes arithmetic, not reasoning.** With Gemma writing one Python expression that we execute, the column and decimal skills reach 100% (`D-MUL10` 58% $\rightarrow$ 100%, `N-SUB-MULTI` +50 points) at a third of the CoT tokens. It fails where the answer is not one formula: `N-DIVTEST` (count the numbers divisible by 2) $-75$ points, `F-MIXED` $-57$.
- **MamayLM does not follow the tool format:** 56% of its outputs have no usable expression; 171 of 172 are multi-line programs with variables and `print`, which our one-expression evaluator does not run.
- **Self-consistency** fixes 27 (Gemma) / 35 (MamayLM) CoT errors and breaks 11 / 12, at 5x the cost.
- **MamayLM's decimal-addition failure is prompt-specific:** `D-ADD` is 18% with CoT but 100% with plan-and-solve and zero-shot.
- **The strategies fail on different problems:** Gemma tool or MamayLM self-consistency solves 97.7% of val, any strategy 99%, against 90.8% for the best single one.
- Gemma zero-shot (27.8%) is not a real score: Gemma reasons anyway and 77% of its answers hit the 32-token limit.

![Prompting strategies, both models](images/prompting_accuracy.png)

### Error analysis

Code: [04_error_analysis.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/04_error_analysis.ipynb).

Every wrong answer gets one category ([error_category](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/common.py)): no answer, truncated, right value in the wrong format, equal to one of the problem's `typical_errors` (a known student misconception), decimal point shifted, arithmetic slip (within 10% or at most 2 wrong digits), other.

- Only 12-23% of the models' errors are student misconceptions; the most frequent are a common divisor instead of a multiple in `N-LCM` and cutting off digits in `N-ROUND`.
- Most other errors are a wrong procedure rather than a wrong digit: a common divisor instead of the greatest one in `N-GCD`, decimals aligned as integers in `D-SUB` (`17,12 - 1,4` $\rightarrow$ `169.8`).
- Self-consistency removes random errors (slips 18 $\rightarrow$ 10 for MamayLM, 'other' 24 $\rightarrow$ 13 for Gemma) but not format errors, because all samples make the same format choice. The 14 problems that both models' best setups miss are mostly systematic: `207 : 10` answered `20.7` instead of `207/10`, "the largest number to reduce 12/48 by" answered with the reduced fraction, and 1 t taken as 100 centners (`16 т 3 ц` $\rightarrow$ `1603`); both models give the same wrong answer.

![Error categories](images/errors_by_category.png)

### Fine-tuning

Code: [05_teacher_data.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06_sft_lora.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb).

Teacher data: [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) solved each of the 1,220 train-part problems twice (CoT prompt of the students, temperature 0.7); a solution is kept only if its answer equals the train answer in value, and its last line is rewritten to the canonical answer. The teacher solves 99.3% of the problems (1,212 kept; 4 of the 8 lost problems were cut at the 768-token limit), so the SFT data covers every skill (at least 96% per skill).

LoRA SFT ([TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft)) of Gemma-3-4B on these 1,212 solutions with the CoT prompt of 02: r 16, alpha 32, attention and MLP projections of the language model, 2 epochs, batch 16, lr 1e-4 cosine, loss on the solution tokens only, float32 on one A100 (Colab), 22 min. Training loss fell from 0.82 to 0.19. Adapter and model card: [mohinska/gemma-3-4b-it-ua-grade5-math-lora](https://huggingface.co/mohinska/gemma-3-4b-it-ua-grade5-math-lora).

- **SFT beats every prompting setup: 96.4% vs 90.8%** for the best one (MamayLM self-consistency, 5x the tokens) and 84.3% for the same prompt without training. Against Gemma CoT it fixes 42 problems and breaks 5; against the best prompting, 21 and 4.
- The gain is where prompting failed: column and multi-digit arithmetic (`N-SUB-MULTI` +50 points, `N-ADD-MULTI` +42, `N-GCD` +30) and `D-SUB` 83%. A teacher of the same size is enough when its solutions are filtered by the answer.
- **`D-MUL10` did not move (58%):** the teacher's solutions end with the canonical answer, but the model still writes `20.7` for `207 : 10` and `0.926` for `926 : 1000`; this is the weakest skill and the one where Gemma tool use reaches 100%.

![SFT vs best prompting per skill](images/sft_cot_gemma_per_skill.png)

### Fine-tuning on Python programs

Code: [08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

The final model writes a short explanation and a Python program that stores the result in `answer`; [sandbox.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/sandbox.py) runs it in a separate process (exact `Fraction` arithmetic, `math`, `gcd`, `lcm`, `isqrt`, school rounding, no other imports, 5 s timeout, memory limit). The code only runs what the model wrote; the answer format follows the statement: a decimal if the statement has a decimal number, else an integer or `a/b` (writing the train answers as programs and running them reproduces all 1,526 of them). A program can count, take a root or round, which one expression ([03](#prompting-strategies): `N-DIVTEST` $-75$ points, `F-MIXED` $-57$) cannot. The recipe (programs as SFT targets, synthetic problems filtered by agreement) follows the idea of the [classmate model card](https://huggingface.co/sophiamandryk/mamaylm-4b-ukr-math-pot-synth); the code, prompts and weights are our own.

- **Teacher programs.** Qwen3-4B-Instruct-2507, 4 samples at temperature 0.7 per train-part problem; a program is kept if it runs to the train answer (at most 2 per problem). Problems with no correct sample get one more attempt with the answer shown to the teacher only (a program that just writes the number is dropped; the student prompt never contains it). Result: 1,211 of 1,220 problems solved without the hint and 7 of the remaining 9 with it, 2,425 programs.
- **Synthetic problems.** Qwen3 writes 3 new problems per train-part problem; copies of train, val or test statements are removed after normalizing quotes, apostrophes and dashes. The answer is accepted if at least 3 of 4 teacher programs agree and an independent CoT solution gives the same value (at most 2 programs kept). Result: of 3,660 generated problems 2,928 were new (732 copies removed) and 2,639 passed the agreement check, giving 5,278 programs.
- **Student.** MamayLM-4B with QLoRA ([bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) 4-bit NF4 base, LoRA r 16, alpha 16, dropout 0, attention and MLP of the language model; TRL + PEFT): 2 epochs, batch 16, lr 2e-4 cosine, 5% warmup, max length 1536, loss on the program only, 7,703 examples (2,425 teacher + 5,278 synthetic programs), 964 steps, 131 min on one L4 (Colab). The 4-bit base differs from the float32 LoRA of 06; it follows the recipe of the model card above.
- **Inference.** LoRA merged into the model, exported to GGUF q8_0 and served by llama.cpp ([llamacpp.py](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/src/llamacpp.py)); greedy plus 5 samples at temperature 0.7, majority vote; greedy or vote is chosen on val. SFT v1 is re-run through the same llama.cpp setup as the baseline.
- **Result.** Val 306 of 306 with greedy decoding and with the 5-sample vote (every skill 100%), against 96.4% for SFT v1 in the same llama.cpp setup (11 problems fixed, none broken); the vote is taken because it ties greedy. No answer is missing on val or test. Public leaderboard 1.00000. Adapter: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program)).


### Bonus

Code: [05_teacher_data.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/05_teacher_data.ipynb), [06_sft_lora.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/06_sft_lora.ipynb), [07_grpo.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/07_grpo.ipynb), [08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb).

- **Distillation from Qwen3.** Qwen3-4B-Instruct is the teacher; its solutions (05) and programs (08) are kept only if they give the train answer. SFT on them gives +12.1 points over the same student prompt (84.3% $\rightarrow$ 96.4%, 06).
- **GRPO.** LoRA on Gemma-3-4B with a reward of 1 for an exact match with the train answer (100 steps, 400 train problems, 4 samples each; [07](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/07_grpo.ipynb)). It did not help: val 83.0% for the base model and 83.3% after GRPO (25 problems fixed, 24 broken), and the training reward stayed flat at about 85%. It took 154 min on Kaggle T4 x2, so GRPO is not in the final model. Likely reasons (not tested): most groups of 4 samples are all correct, so there is little to reinforce, and the weak skills fail the same way in every sample. We did not try GRPO on Python programs; the program format already removes arithmetic errors, so there would be even fewer errors to reward.

![GRPO training reward](images/grpo_cot_gemma_reward.png)

- **Synthetic data.** Qwen3 writes 3 new problems per train-part problem; they are kept by agreement of programs and an independent CoT solution (08). Measured effect on val: the same recipe on the teacher programs only vs teacher + synthetic, teacher programs only 99.3% (304 of 306) with greedy decoding and 100.0% with the vote, teacher + synthetic 100.0% for both, so the synthetic data adds 0.7 points (2 problems) for greedy and nothing for the vote. One run with one seed on 306 problems, so the difference may be noise.

### Unsuccessful attempts

- **vLLM on Kaggle T4:** it refuses float16 for Gemma 3, and in float32 its Triton attention kernel needs 80 KB of shared memory for head size 256 while T4 has 64 KB. We generate with transformers (slower, no custom kernels) and llama.cpp.
- **Few-shot from train** (Gemma 9.2%, MamayLM 33.0%): the examples were written as `Задача: ... Відповідь: ...` and the real problem came last in the same form, so the models wrote and solved a problem of their own. Examples as separate chat turns should fix it.
- **One-expression tool use on MamayLM** (41.5%): 56% of its outputs were multi-line programs that our one-expression evaluator does not run; this is why the final model writes full programs.

## Final model and reproducibility

**Final model:** MamayLM-4B + LoRA adapter trained on verified teacher and synthetic Python programs ([08_sft_program.ipynb](https://github.com/mohinska/ai-hw4-ua-school-math/blob/main/notebooks/08_sft_program.ipynb)); adapter and model card: [mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program](https://huggingface.co/mohinska/mamaylm-gemma-3-4b-it-ua-grade5-math-lora-program). Inference: llama.cpp GGUF q8_0, 5-sample vote (it ties greedy on val, 306 of 306).

| Selected submission | Notebook | Val | Public LB | Private LB |
|---|---|---:|---:|---:|
| 1. MamayLM-4B, QLoRA on teacher + synthetic Python programs, 5-sample vote | 08 | 100.0% | 1.00000 | 1.00000 |

Only this submission was made; it is the one selected.

Run: notebooks `02`-`07` and `08` run on Kaggle (GPU T4, Internet on, competition data attached, `HF_TOKEN` in Secrets); the first cell clones this repository and imports `src/`. Run them in numeric order with `FINAL = True`; `04` and later attach the outputs of earlier notebooks. `06` and `08` also run on Colab (A100 or L4, `HF_TOKEN` and `KAGGLE_API_TOKEN` in Colab Secrets): Setup downloads the data and the earlier outputs with the Kaggle API. `01_eda` runs locally: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, data into `data/` with `kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026`. Seed 42.

```
notebooks/
  01_eda.ipynb             data overview (local)
  02_baseline.ipynb        Gemma-3-4B and MamayLM-4B, CoT baseline (Kaggle GPU)
  03_prompting.ipynb       prompting strategies, both models (Kaggle GPU)
  04_error_analysis.ipynb  per-skill accuracy, typical errors (Kaggle CPU)
  05_teacher_data.ipynb    Qwen3 solutions for the train part, checked against the answer (Kaggle GPU)
  06_sft_lora.ipynb        LoRA SFT vs best prompting (Kaggle GPU or Colab A100)
  07_grpo.ipynb            GRPO on verifiable answers (Kaggle GPU)
  08_sft_program.ipynb     SFT on verified teacher + synthetic Python programs, greedy and vote, final submission (Colab A100 / L4)
src/
  common.py                data loading, fixed val split, answer normalization, submission checks
  llm.py                   model loading and batched generation (transformers)
  prompts.py               prompt templates, answer extraction, executing model-written code
  sandbox.py               runs one model-written Python program in its own process
  llamacpp.py              llama.cpp inference (GGUF q8_0, llama-server)
  train.py                 fine-tuning data and training helpers
```


## Conclusion

Moving from chain-of-thought to a short Python program that the sandbox executes was the largest step: base CoT answers 83-84% of val, tool use with one expression 88.2%, SFT on verified Qwen3 chain-of-thought solutions 96.4%, and SFT on verified programs (teacher + synthetic) 100.0% (306 of 306) with a public score of 1.00000. The synthetic problems helped only a little for greedy decoding (+0.7 points) and not with the vote, and GRPO on chain-of-thought did not help (83.0% to 83.3%). The main limit is that val is saturated, so it cannot rank the final variants, and that the ablation is one run with one seed.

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
