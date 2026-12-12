"""Fine-tuning: teacher solutions checked against the answer, SFT data, GRPO reward, model card and publishing."""
import re
import unicodedata
from collections import Counter

import pandas as pd

from common import ANSWER_COL, ID_COL, SKILL_COL, TEXT_COL, as_number, normalize_answer
from prompts import (ANSWER_MARKER, TEMPLATES, build_conversations, build_messages, extract_answer, extract_expression, extract_program,
                     parse_output, pick_examples, safe_eval)

PROBLEM_MARKER = re.compile(r"задача\s*[:：]", re.IGNORECASE)
PROBLEM_END = re.compile(r"\n\s*\n|відповідь\s*[:：]|розв.язання", re.IGNORECASE)
STATEMENT_CHARS = (10, 400)   # generated statements outside this length are parsing failures


def canonical_solution(output, answer):
    """The solution with its final line rewritten to the canonical answer ("Відповідь: 207/10"):
    everything before the last "Відповідь:" plus the answer. None if the output has no such line."""
    text = output.strip()
    markers = list(ANSWER_MARKER.finditer(text))
    if not markers:
        return None
    return f"{text[:markers[-1].start()].rstrip()}\nВідповідь: {answer}".strip()


def is_verified(output, answer, parse="answer", statement=None):
    """parse="answer": the output ends with "Відповідь:" and its number has the same value as the reference answer
    (the format may differ: 20.7 for 207/10 is accepted and rewritten by canonical_solution).
    parse="program": the program runs and its `answer` equals the reference answer exactly (value and format)."""
    if parse == "program":
        return parse_output(output, "program", statement)[2] == answer
    stated, has_marker = extract_answer(output)
    if not has_marker or stated is None:
        return False
    value = as_number(normalize_answer(stated))
    return value is not None and value == as_number(answer)


def verify_solutions(df, generations, teacher, max_per_problem=1, parse="answer"):
    """Teacher solutions that reach the reference answer, at most max_per_problem per problem
    (CoT: final line in canonical form; program: as written, its executed result already equals the answer).
    Returns (solutions table, per-problem table with the number of samples and of verified ones)."""
    rows, stats = [], []
    for (_, problem), generation in zip(df.iterrows(), generations):
        verified = [o for o in generation["outputs"] if is_verified(o, problem[ANSWER_COL], parse, problem[TEXT_COL])]
        stats.append({ID_COL: problem[ID_COL], SKILL_COL: problem[SKILL_COL],
                      "samples": len(generation["outputs"]), "verified": len(verified)})
        for output in list(dict.fromkeys(verified))[:max_per_problem]:   # distinct outputs only
            solution = canonical_solution(output, problem[ANSWER_COL]) if parse == "answer" else output.strip()
            rows.append({ID_COL: problem[ID_COL], SKILL_COL: problem[SKILL_COL], TEXT_COL: problem[TEXT_COL],
                         ANSWER_COL: problem[ANSWER_COL], "solution": solution, "teacher": teacher})
    columns = [ID_COL, SKILL_COL, TEXT_COL, ANSWER_COL, "solution", "teacher"]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(stats)


def synthetic_requests(pool, counts, n_shots=3):
    """Prompts for new problems: counts[skill] per skill, each showing n_shots train-part problems of the skill
    with their answers (a different random choice per prompt). Returns (skills, conversations)."""
    skills, conversations = [], []
    for k in range(max(counts.values())):
        examples = pick_examples(pool, n_shots, seed=k)
        for skill, n in counts.items():
            if k < n:
                skills.append(skill)
                conversations.append(build_messages("", "new_problem", examples[skill]))
    return skills, conversations


DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")   # hyphen look-alikes -> "-"
QUOTES = re.compile("[\u2019\u2018\u02bc`\u00b4'\u201c\u201d\u00ab\u00bb\"]")     # apostrophes and quotes: dropped


def normalize_statement(text):
    """Statement key for duplicate checks: NFKC, lower case, apostrophes and quotes dropped, dashes unified,
    decimal comma as a dot, one space (a copy that differs only by ’ vs ' or – vs - is still a copy)."""
    text = QUOTES.sub("", unicodedata.normalize("NFKC", text).lower().translate(DASHES))
    return " ".join(text.replace(",", ".").split())


def parse_problem(output):
    """Statement of a generated problem: the text after the last "Задача:" up to a blank line, an answer or a solution;
    None if its length is outside STATEMENT_CHARS."""
    text = PROBLEM_MARKER.split(output)[-1]
    text = " ".join(PROBLEM_END.split(text)[0].replace("*", "").split())
    return text if STATEMENT_CHARS[0] <= len(text) <= STATEMENT_CHARS[1] else None


def new_problems(skills, generations, known_statements):
    """Generated problems -> table (id, skill, statement, reason): reason is "" for a kept problem, else why it was
    dropped (not parsed, a copy of a known statement, e.g. of val or test, or of an earlier generated one)."""
    seen = {normalize_statement(s) for s in known_statements}
    rows = []
    for i, (skill, generation) in enumerate(zip(skills, generations)):
        statement = parse_problem(generation["outputs"][0])
        key = statement and normalize_statement(statement)
        reason = "not parsed" if statement is None else "duplicate" if key in seen else ""
        seen.add(key)
        rows.append({ID_COL: f"syn{i:05d}", SKILL_COL: skill, TEXT_COL: statement or "", "reason": reason})
    return pd.DataFrame(rows)


NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)?")


def uses_statement_numbers(code, statement):
    """False for a hard-coded answer: a program (comments ignored) that uses none of the statement's numbers."""
    numbers = {n.replace(",", ".") for n in NUMBER_TOKEN.findall(statement)}
    used = {n.replace(",", ".") for n in NUMBER_TOKEN.findall(re.sub(r"#.*", "", code))}
    return not numbers or bool(numbers & used)


def verify_hinted(problems, generations, teacher):
    """One program per problem the teacher did not solve on its own: it was shown the answer, so a program is kept
    only if it runs to the answer and uses a number of the statement (a hard-coded answer is dropped).
    Same columns as verify_solutions."""
    rows = []
    for (_, problem), generation in zip(problems.iterrows(), generations):
        for output in generation["outputs"]:
            code = extract_program(output)
            if is_verified(output, problem[ANSWER_COL], "program", problem[TEXT_COL]) and uses_statement_numbers(code, problem[TEXT_COL]):
                rows.append({ID_COL: problem[ID_COL], SKILL_COL: problem[SKILL_COL], TEXT_COL: problem[TEXT_COL],
                             ANSWER_COL: problem[ANSWER_COL], "solution": output.strip(), "teacher": f"{teacher} (answer shown)"})
                break
    return pd.DataFrame(rows, columns=[ID_COL, SKILL_COL, TEXT_COL, ANSWER_COL, "solution", "teacher"])


def agreed_answers(problems, program_generations, cot_generations, min_agree=3):
    """Answer of each new problem, which has no reference: the answer that at least min_agree of the teacher's programs
    give (executed, format by the statement), kept only if the teacher's independent step-by-step solution reaches the
    same value; None otherwise."""
    answers = []
    for statement, programs, cot in zip(problems[TEXT_COL], program_generations, cot_generations):
        votes = Counter(parse_output(o, "program", statement)[2] for o in programs["outputs"])
        votes.pop("", None)
        answer, count = votes.most_common(1)[0] if votes else (None, 0)
        stated, has_marker = extract_answer(cot["outputs"][0])
        agrees = has_marker and stated is not None and as_number(normalize_answer(stated)) == as_number(answer or "")
        answers.append(answer if count >= min_agree and agrees else None)
    return answers


def tool_answer(output):
    """Answer of a tool-mode solution: the evaluated expression after "Вираз:" (canonical, format as in the data:
    an integer divided by 10 stays a fraction), None if it does not run. No fallback to a stated number."""
    expression, _ = extract_expression(output)
    return safe_eval(expression) if expression else None


# LoRA on the language model only: Gemma 3 loads with its vision tower, which text problems never use
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def grpo_dataset(df, template, examples_by_skill=None):
    """GRPO prompts: {"prompt": chat messages, "answer": reference answer} per problem (datasets.Dataset)."""
    from datasets import Dataset
    conversations = build_conversations(df, template, examples_by_skill)
    return Dataset.from_list([{"prompt": c, "answer": a} for c, a in zip(conversations, df[ANSWER_COL])])


def exact_match_reward(parse="answer"):
    """GRPO reward: 1 if the completion's canonical prediction equals the reference answer (the competition
    metric, so the answer format is rewarded too), else 0. parse="tool" executes the model's expression."""
    def exact_match(completions, answer, **kwargs):
        texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]   # chat or plain completions
        return [float(parse_output(text, parse)[2] == ref) for text, ref in zip(texts, answer)]
    return exact_match


def sft_dataset(solutions, template):
    """SFT examples: the student's prompt -> the verified teacher solution (prompt-completion format, so the loss
    is computed on the solution only). datasets.Dataset with "prompt" and "completion" chat messages."""
    from datasets import Dataset
    conversations = build_conversations(solutions, template)
    return Dataset.from_list([{"prompt": c, "completion": [{"role": "assistant", "content": s}]}
                              for c, s in zip(conversations, solutions["solution"])])


def model_card(repo_id, base_model, template, data, lora, training, results, code_url):
    """Hugging Face model card (README.md) of a LoRA adapter: base model, training data and how it was made,
    training setup, accuracy on the validation split. data, lora, training: {name: value}; results: {setup: accuracy}."""
    def rows(values):
        return "\n".join(f"| {k} | {v} |" for k, v in values.items())
    return f"""---
base_model: {base_model}
library_name: peft
license: gemma
language: [uk]
tags: [lora, sft, math, distillation]
---

# {repo_id.split("/")[-1]}

LoRA adapter for [{base_model}](https://huggingface.co/{base_model}) that solves Ukrainian grade-5 math word problems
(prompt and answer format below). Homework 4 of the AI course at UCU (Kaggle competition on Kmit Math 5).
Code: {code_url}

## Training data

Distillation with rejection sampling: an open teacher model solved the problems of the train part of a fixed split of the
competition's `train.csv` (the validation problems were never used); a solution was kept only if its answer equals
the reference answer (how it was checked: see the table). No proprietary models were used.

| | |
|---|---|
{rows(data)}

## Training setup

Prompt (the same at training and inference, `{{statement}}` is the problem):

```
{TEMPLATES[template]}
```

| LoRA | |
|---|---|
{rows(lora)}

| Training | |
|---|---|
{rows(training)}

## Results

Exact-match accuracy on the validation split (stratified by skill, seed 42), greedy decoding:

| Setup | Accuracy |
|---|---|
{rows({k: f"{v:.1%}" for k, v in results.items()})}

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("{base_model}")
model = AutoModelForCausalLM.from_pretrained("{base_model}", dtype="float32")   # Gemma 3 overflows in float16
model = PeftModel.from_pretrained(model, "{repo_id}").merge_and_unload()
```
"""


def publish_adapter(adapter_dir, repo_id, card):
    """Write the model card into the adapter folder and upload the folder to a public Hugging Face model repo.
    Needs HF_TOKEN with write access. Returns the repo URL."""
    import os
    from huggingface_hub import HfApi
    with open(os.path.join(adapter_dir, "README.md"), "w") as f:
        f.write(card)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=adapter_dir, repo_id=repo_id, repo_type="model")
    return f"https://huggingface.co/{repo_id}"


if __name__ == "__main__":
    assert parse_problem("Ось нова задача.\nЗадача: Обчисли: 315 : 10\n\nВідповідь: 63/2") == "Обчисли: 315 : 10"
    assert parse_problem("**Задача:** У Олі було 12 яблук. Відповідь: 7") == "У Олі було 12 яблук."
    assert parse_problem("Задача: 5") is None
    kept = new_problems(["A", "A", "A"], [{"outputs": [f"Задача: {s}"]} for s in ["Обчисли 2,5 + 1", "обчисли 2.5  + 1", "Обчисли 7 + 8"]],
                        ["Обчисли 7 + 8"])
    assert kept["reason"].tolist() == ["", "duplicate", "duplicate"], kept
    assert normalize_statement("Знайди об\u2019єм куба з ребром 8 дм.") == normalize_statement("Знайди об'єм куба з ребром 8 дм.")
    assert normalize_statement("Обчисли 5 \u2013 3") == normalize_statement("обчисли 5 - 3") != normalize_statement("Обчисли 5 + 3")
    code = lambda value: f"Пояснення.\n```python\nanswer = {value}\n```"
    synthetic = pd.DataFrame({TEXT_COL: ["Додай 2 і 3.", "Додай 2 і 3.", "Додай 2 і 3.", "Додай 2 і 3."]})
    programs = [{"outputs": [code("2 + 3")] * 3 + [code("9")]}, {"outputs": [code("2 + 3")] * 2 + [code("9")] * 2},
                {"outputs": [code("2 + 3")] * 4}, {"outputs": [code("2 + 3")] * 4}]
    cots = [{"outputs": ["Відповідь: 5"]}, {"outputs": ["Відповідь: 5"]}, {"outputs": ["Відповідь: 6"]}, {"outputs": ["Просто п'ять"]}]
    assert agreed_answers(synthetic, programs, cots) == ["5", None, None, None]   # 3 of 4 agree + CoT; 2 of 4; CoT differs; CoT has no answer
    assert uses_statement_numbers("answer = 207 / 10", "Поділи 207 на 10.") and uses_statement_numbers("answer = 2.5 * 4", "Помнож 2,5 на 4.")
    assert not uses_statement_numbers("answer = 20.7  # 207 / 10", "Поділи 207 на 10.") and not uses_statement_numbers("answer = 12", "Площа 144.")
    hinted_problems = pd.DataFrame({ID_COL: ["a", "b", "c"], SKILL_COL: ["S"] * 3, TEXT_COL: ["Площа 144.", "Площа 144.", "Площа 144."], ANSWER_COL: ["12"] * 3})
    hinted = verify_hinted(hinted_problems, [{"outputs": [code("12"), code("isqrt(144)")]}, {"outputs": [code("12")]}, {"outputs": [code("13")]}], "T")
    assert hinted[ID_COL].tolist() == ["a"] and "isqrt(144)" in hinted["solution"][0] and hinted["teacher"][0].endswith("(answer shown)")
    assert tool_answer("Треба поділити.\nВираз: 207 / 10") == "207/10" and tool_answer("Вираз: 2.07 * 10") == "20.7"
    assert canonical_solution("207 : 10 = 20,7\nВідповідь: 20,7", "207/10") == "207 : 10 = 20,7\nВідповідь: 207/10"
    assert canonical_solution("Крок 1.\nВідповідь: **12**.", "12") == "Крок 1.\nВідповідь: 12"
    assert canonical_solution("Отже, 12", "12") is None
    assert is_verified("Відповідь: 20,7", "207/10") and is_verified("Відповідь: 1 220 грн", "1220")
    assert not is_verified("Відповідь: 21", "207/10") and not is_verified("Сума 12", "12")
    problems = pd.DataFrame({ID_COL: ["a", "b"], SKILL_COL: ["S", "S"], TEXT_COL: ["x", "y"], ANSWER_COL: ["5", "7"]})
    gens = [{"outputs": ["Відповідь: 5", "Відповідь: 5", "Відповідь: 6"]}, {"outputs": ["Відповідь: 8"]}]
    solutions, stats = verify_solutions(problems, gens, "teacher", max_per_problem=2)
    assert list(solutions[ID_COL]) == ["a"] and list(stats["verified"]) == [2, 0]   # duplicate output kept once
    reward = exact_match_reward()
    completions = [[{"role": "assistant", "content": "Відповідь: 20,7"}], [{"role": "assistant", "content": "Відповідь: 207/10"}]]
    assert reward(completions, ["207/10", "207/10"]) == [0.0, 1.0]   # exact match, as the metric: 20.7 != 207/10
    assert exact_match_reward("tool")(["Вираз: 207 / 10"], ["207/10"]) == [1.0]
    card = model_card("user/adapter", "google/gemma-3-4b-it", "cot", {"SFT examples": 2}, {"r": 16}, {"epochs": 2},
                      {"base CoT": 0.843, "SFT": 0.9}, "https://github.com/x/y")
    assert "base_model: google/gemma-3-4b-it" in card and "| SFT | 90.0% |" in card and "Міркуй крок за кроком" in card
    print("train.py self-check passed")
