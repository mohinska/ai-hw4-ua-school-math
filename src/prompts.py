"""Prompt templates, answer extraction from model outputs, predictions table."""
import re

import pandas as pd

from common import ANSWER_COL, ID_COL, SKILL_COL, TEXT_COL, normalize_answer

TEMPLATES = {
    # baseline: the reference setup from the task description (Ukrainian CoT, ends with "Відповідь: <число>")
    "cot": ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком.\n"
            "В останньому рядку напиши лише відповідь у форматі:\nВідповідь: <число>\n\n"
            "Задача: {statement}"),
}

ANSWER_MARKER = re.compile(r"відповідь\s*[:：]", re.IGNORECASE)
# 1220 | 1 220 (grouped thousands) | 17,7 | 17.7 | 9/10 | -5
NUMBER = re.compile(r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*-?\d+(?:[.,]\d+)?)?")
LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")


def build_messages(statement, strategy="cot"):
    """Chat messages for one problem."""
    return [{"role": "user", "content": TEMPLATES[strategy].format(statement=statement)}]


def extract_answer(output):
    """The number the model gave as its answer: first number after the last "Відповідь:",
    else the last number in the output. Returns (number text or None, whether the marker was found)."""
    text = LATEX_FRAC.sub(r"\1/\2", output).replace("\u2212", "-")
    text = re.sub(r"[*$\\]|boxed|text", "", text)
    markers = list(ANSWER_MARKER.finditer(text))
    if markers:
        found = NUMBER.search(text, markers[-1].end())
        if found:
            return found.group(), True
    numbers = NUMBER.findall(text)
    return (numbers[-1] if numbers else None), bool(markers)


def to_predictions(df, generations, model, strategy):
    """Predictions table: one row per problem with the raw output, the extracted and normalized answer,
    and correctness when df has answers. generations: list of dicts from llm.generate (n=1)."""
    outputs = [g["outputs"][0] for g in generations]
    extracted = [extract_answer(o) for o in outputs]
    preds = pd.DataFrame({
        ID_COL: df[ID_COL].to_numpy(), SKILL_COL: df[SKILL_COL].to_numpy(), TEXT_COL: df[TEXT_COL].to_numpy(),
        "model": model, "strategy": strategy, "output": outputs,
        "extracted": [e for e, _ in extracted], "has_marker": [m for _, m in extracted],
        "truncated": [g["truncated"] for g in generations], "n_tokens": [g["n_tokens"] for g in generations],
    })
    preds["pred"] = preds["extracted"].map(normalize_answer).fillna("")
    if ANSWER_COL in df:
        preds[ANSWER_COL] = df[ANSWER_COL].to_numpy()
        preds["correct"] = preds["pred"] == preds[ANSWER_COL]
    return preds


if __name__ == "__main__":
    cases = {
        "Крок 1: 10 · 60 = 600\nВідповідь: 600": ("600", True),
        "Отже, 1 220 грн.\nВідповідь: 1 220 грн": ("1 220", True),
        "Відповідь: 17,7 см": ("17,7", True),
        "Відповідь: **\\frac{9}{10}**": ("9/10", True),
        "Відповідь: $\\boxed{207/10}$": ("207/10", True),
        "Спершу 5, потім 6. Відповідь: 11.": ("11", True),
        "Відповідь: 3. Перевірка: 3 + 4 = 7": ("3", True),
        "Сума дорівнює 42": ("42", False),
        "не знаю": (None, False),
    }
    for output, expected in cases.items():
        assert extract_answer(output) == expected, (output, extract_answer(output), expected)
    print("extract_answer: ok")
