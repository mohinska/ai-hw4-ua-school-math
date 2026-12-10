"""Fine-tuning: teacher solutions checked against the answer (SFT data) and GRPO with an exact-match reward."""
import pandas as pd

from common import ANSWER_COL, ID_COL, SKILL_COL, TEXT_COL, as_number, normalize_answer
from prompts import ANSWER_MARKER, build_conversations, extract_answer, extract_expression, parse_output, safe_eval


def canonical_solution(output, answer):
    """The solution with its final line rewritten to the canonical answer ("Відповідь: 207/10"):
    everything before the last "Відповідь:" plus the answer. None if the output has no such line."""
    text = output.strip()
    markers = list(ANSWER_MARKER.finditer(text))
    if not markers:
        return None
    return f"{text[:markers[-1].start()].rstrip()}\nВідповідь: {answer}".strip()


def is_verified(output, answer, parse="answer"):
    """parse="answer": the output ends with "Відповідь:" and its number has the same value as the reference answer
    (the format may differ: 20.7 for 207/10 is accepted and rewritten by canonical_solution).
    parse="tool": the expression after "Вираз:" evaluates exactly to the answer (no fallback to a stated number)."""
    if parse == "tool":
        expression, _ = extract_expression(output)
        return expression is not None and safe_eval(expression) == answer
    stated, has_marker = extract_answer(output)
    if not has_marker or stated is None:
        return False
    value = as_number(normalize_answer(stated))
    return value is not None and value == as_number(answer)


def verify_solutions(df, generations, teacher, max_per_problem=1, parse="answer"):
    """Teacher solutions that reach the reference answer, at most max_per_problem per problem
    (CoT: final line in canonical form; tool: as written, the expression already gives the answer).
    Returns (solutions table, per-problem table with the number of samples and of verified ones)."""
    rows, stats = [], []
    for (_, problem), generation in zip(df.iterrows(), generations):
        verified = [o for o in generation["outputs"] if is_verified(o, problem[ANSWER_COL], parse)]
        stats.append({ID_COL: problem[ID_COL], SKILL_COL: problem[SKILL_COL],
                      "samples": len(generation["outputs"]), "verified": len(verified)})
        for output in list(dict.fromkeys(verified))[:max_per_problem]:   # distinct outputs only
            solution = canonical_solution(output, problem[ANSWER_COL]) if parse == "answer" else output.strip()
            rows.append({ID_COL: problem[ID_COL], SKILL_COL: problem[SKILL_COL], TEXT_COL: problem[TEXT_COL],
                         ANSWER_COL: problem[ANSWER_COL], "solution": solution, "teacher": teacher})
    columns = [ID_COL, SKILL_COL, TEXT_COL, ANSWER_COL, "solution", "teacher"]
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(stats)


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


if __name__ == "__main__":
    assert canonical_solution("207 : 10 = 20,7\nВідповідь: 20,7", "207/10") == "207 : 10 = 20,7\nВідповідь: 207/10"
    assert canonical_solution("Крок 1.\nВідповідь: **12**.", "12") == "Крок 1.\nВідповідь: 12"
    assert canonical_solution("Отже, 12", "12") is None
    assert is_verified("Відповідь: 20,7", "207/10") and is_verified("Відповідь: 1 220 грн", "1220")
    assert not is_verified("Відповідь: 21", "207/10") and not is_verified("Сума 12", "12")
    problems = pd.DataFrame({ID_COL: ["a", "b"], SKILL_COL: ["S", "S"], TEXT_COL: ["x", "y"], ANSWER_COL: ["5", "7"]})
    gens = [{"outputs": ["Відповідь: 5", "Відповідь: 5", "Відповідь: 6"]}, {"outputs": ["Відповідь: 8"]}]
    solutions, stats = verify_solutions(problems, gens, "teacher", max_per_problem=2)
    assert list(solutions[ID_COL]) == ["a"] and list(stats["verified"]) == [2, 0]   # duplicate output kept once
    assert is_verified("Ділимо.\nВираз: 207 / 10", "207/10", "tool") and not is_verified("Вираз: 207 / 10", "20.7", "tool")
    assert not is_verified("Відповідь: 207/10", "207/10", "tool")   # a tool solution must have a working expression
    reward = exact_match_reward()
    completions = [[{"role": "assistant", "content": "Відповідь: 20,7"}], [{"role": "assistant", "content": "Відповідь: 207/10"}]]
    assert reward(completions, ["207/10", "207/10"]) == [0.0, 1.0]   # exact match, as the metric: 20.7 != 207/10
    assert exact_match_reward("tool")(["Вираз: 207 / 10"], ["207/10"]) == [1.0]
    print("train.py self-check passed")
