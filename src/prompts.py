"""Prompt templates, few-shot selection, answer extraction, execution of model-written expressions and programs, predictions table."""
import ast
import math
import os
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

import pandas as pd

from common import ANSWER_COL, ID_COL, SEED, SKILL_COL, TEXT_COL, normalize_answer
from sandbox import integer_args, round_half_up

ANSWER_LINE = "В останньому рядку напиши лише відповідь у форматі:\nВідповідь: <число>"
PROGRAM_TOOLS = ("Можна: + - * / ** // % (остача), цикли, sum, len, range, gcd(a, b), "
                 "lcm(a, b), isqrt(n) (квадратний корінь з повного квадрата), round(x, n) (шкільне округлення: "
                 "n = -1 до десятків, -2 до сотень, -3 до тисяч), import math. Десяткові дроби пиши з крапкою.")
TEMPLATES = {
    # direct answer, no reasoning
    "zero_shot": "Розв'яжи задачу з математики для 5 класу. " + ANSWER_LINE + "\n\nЗадача: {statement}",
    # baseline: the reference setup from the task description (Ukrainian CoT, ends with "Відповідь: <число>")
    "cot": ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком.\n" + ANSWER_LINE
            + "\n\nЗадача: {statement}"),
    # Plan-and-Solve (Wang et al., 2023): understand, make a plan, carry it out with care on every calculation
    "plan_solve": ("Розв'яжи задачу з математики для 5 класу. Спочатку зрозумій, що треба знайти, і склади план "
                   "розв'язання. Потім виконай план крок за кроком, уважно перевіряючи кожне обчислення.\n"
                   + ANSWER_LINE + "\n\nЗадача: {statement}"),
    # CoT + solved problems of the same skill from the train part (statement and its answer from train.csv)
    "few_shot": ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком.\n" + ANSWER_LINE
                 + "\n\nПриклади задач цього типу з правильними відповідями (відповідь записуй у такому самому "
                   "форматі):\n\n{examples}\n\nЗадача: {statement}"),
    # tool use (program-of-thought): the model writes one Python expression, safe_eval computes it
    "tool": ("Розв'яжи задачу з математики для 5 класу. Обчислення виконає Python, тому сам не рахуй.\n"
             "Коротко поясни, що треба знайти, і запиши розв'язок одним виразом Python. Можна використовувати "
             "+ - * / ** та дужки, // (неповна частка), % (остача), gcd(a, b), lcm(a, b), "
             "round(x, n) (n = -2 означає до сотень). Десяткові дроби пиши з крапкою.\n"
             "В останньому рядку напиши лише вираз у форматі:\nВираз: <вираз>\n\nЗадача: {statement}"),
    # tool use with a program (08): the model writes Python that stores the result in `answer`; sandbox.py runs it.
    # An expression cannot count (N-DIVTEST) or take a root (G-AREA): a program can
    "program": ("Розв'яжи задачу з математики для 5 класу. Обчислення виконає Python, тому сам не рахуй.\n"
                "Коротко поясни, що треба знайти, і напиши програму Python в одному блоці ```python, яка записує "
                "результат у змінну answer. " + PROGRAM_TOOLS + "\n\nЗадача: {statement}"),
    # the same for a problem the teacher did not solve: it is shown the right answer (never shown to the student)
    "program_hint": ("Розв'яжи задачу з математики для 5 класу. Обчислення виконає Python, тому сам не рахуй.\n"
                     "Правильна відповідь: {answer}. Коротко поясни розв'язання і напиши програму Python в одному блоці "
                     "```python, яка обчислює цю відповідь з чисел умови й записує її у змінну answer. Не записуй "
                     "відповідь готовим числом. " + PROGRAM_TOOLS + "\n\nЗадача: {statement}"),
    # synthetic data (08): the teacher writes a new problem of the type of the train-part examples (no statement)
    "new_problem": ("Ось задачі з математики для 5 класу одного типу з правильними відповідями:\n\n{examples}\n\n"
                    "Склади одну нову задачу цього самого типу: та сама дія і той самий вигляд відповіді, але інші "
                    "числа (для текстової задачі інший сюжет). Не розв'язуй її. Напиши лише умову у форматі:\n"
                    "Задача: <умова>"),
}

N_SHOTS = 3               # few-shot examples per skill
GREEDY = {"temperature": 0.0, "max_tokens": 1024}
# Prompting strategies (03): template, how the answer is parsed, decoding; saved_as: the name 02 saved CoT under
STRATEGIES = {
    "zero_shot": {"template": "zero_shot", "parse": "answer", "sampling": {"temperature": 0.0, "max_tokens": 32}},
    "cot": {"template": "cot", "parse": "answer", "sampling": GREEDY, "saved_as": "baseline"},
    "plan_solve": {"template": "plan_solve", "parse": "answer", "sampling": GREEDY},
    "few_shot": {"template": "few_shot", "parse": "answer", "sampling": GREEDY},
    "tool": {"template": "tool", "parse": "tool", "sampling": {"temperature": 0.0, "max_tokens": 512}},
    "program": {"template": "program", "parse": "program", "sampling": {"temperature": 0.0, "max_tokens": 512}},
    "self_consistency": {"template": "cot", "parse": "answer", "sampling": {"temperature": 0.7, "max_tokens": 1024, "n": 5}},
}

ANSWER_MARKER = re.compile(r"відповідь\s*[:：]", re.IGNORECASE)
EXPRESSION_MARKER = re.compile(r"вираз\s*[:：]", re.IGNORECASE)
CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
# 1220 | 1 220 (grouped thousands) | 17,7 | 17.7 | 9/10 | -5
NUMBER = re.compile(r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*-?\d+(?:[.,]\d+)?)?")
LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")

MAX_POWER = 64            # safe_eval: largest exponent, keeps model-written ** from hanging
MAX_DIGITS = 30           # safe_eval: results with more digits are treated as a failed expression


def pick_examples(pool, n_shots=N_SHOTS, seed=SEED):
    """Few-shot examples per skill: n_shots (statement, answer) pairs sampled from pool, the train part only."""
    return {skill: list(rows.sample(min(n_shots, len(rows)), random_state=seed)[[TEXT_COL, ANSWER_COL]]
                        .itertuples(index=False, name=None))
            for skill, rows in pool.groupby(SKILL_COL)}


def build_messages(statement, template="cot", examples=(), answer=""):
    """Chat messages for one problem: one user message (Gemma's chat template has no system role)."""
    shots = "\n\n".join(f"Задача: {s}\nВідповідь: {a}" for s, a in examples)
    return [{"role": "user", "content": TEMPLATES[template].format(statement=statement, examples=shots, answer=answer)}]


def build_conversations(df, template, examples_by_skill=None):
    """Messages for every row of df; few-shot templates get the examples of the row's skill."""
    examples_by_skill = examples_by_skill or {}
    answers = df[ANSWER_COL] if ANSWER_COL in df else [""] * len(df)   # only the "program_hint" template shows it
    return [build_messages(statement, template, examples_by_skill.get(skill, ()), answer)
            for statement, skill, answer in zip(df[TEXT_COL], df[SKILL_COL], answers)]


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


def extract_expression(output):
    """The expression the model wrote: the rest of the line after the last "Вираз:", else the last line
    of the last code block. Returns (expression text or None, whether the marker was found)."""
    markers = list(EXPRESSION_MARKER.finditer(output))
    if markers:
        line = output[markers[-1].end():].strip().split("\n")[0]
    else:
        blocks = CODE_BLOCK.findall(output)
        lines = [ln for ln in blocks[-1].split("\n") if ln.strip()] if blocks else []
        line = lines[-1] if lines else ""
    line = line.strip().strip("`$*").strip()
    line = line.replace("×", "*").replace("·", "*").replace("÷", "/").replace("\u2212", "-")
    line = re.sub(r"^[A-Za-z_]\w*\s*=\s*", "", line)   # "answer = 3 * 4" -> "3 * 4"
    return (line or None), bool(markers)


FUNCTIONS = {"gcd": integer_args(math.gcd), "lcm": integer_args(math.lcm), "round": round_half_up,
             "abs": abs, "min": min, "max": max}
BINARY_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
              ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}


def evaluate(node, source, state):
    """Exact value of an arithmetic AST node as a Fraction; state["decimal"] is set if a decimal literal is used."""
    if isinstance(node, ast.Expression):
        return evaluate(node.body, source, state)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(source, node)
        state["decimal"] |= "." in literal
        return Fraction(literal)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = evaluate(node.operand, source, state)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, power = evaluate(node.left, source, state), evaluate(node.right, source, state)
        if power.denominator != 1 or abs(power) > MAX_POWER:
            raise ValueError("unsupported power")
        return base ** int(power)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPS:
        return BINARY_OPS[type(node.op)](evaluate(node.left, source, state), evaluate(node.right, source, state))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS \
            and not node.keywords:
        return Fraction(FUNCTIONS[node.func.id](*(evaluate(a, source, state) for a in node.args)))
    raise ValueError(f"unsupported expression: {type(node).__name__}")


def safe_eval(expression):
    """Run a model-written arithmetic expression without exec: numbers, + - * / // % **, gcd, lcm, round,
    abs, min, max. Exact arithmetic with fractions. Returns the canonical answer string or None.
    Format follows the data: a decimal answer only if the model used decimal numbers, else integer or a/b."""
    try:
        source = expression.strip()
        state = {"decimal": False}
        value = evaluate(ast.parse(source, mode="eval"), source, state)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return None
    return format_value(value, state["decimal"])


def format_value(value, decimal):
    """Canonical answer string of an exact value: a decimal only if the solution used decimal numbers and the
    value is a finite decimal, else an integer or a/b. None if the value has too many digits."""
    if len(str(abs(value.numerator))) > MAX_DIGITS:
        return None
    finite_decimal = all(p in (2, 5) for p in prime_factors(value.denominator))
    if decimal and finite_decimal:
        return normalize_answer(str(Decimal(value.numerator) / Decimal(value.denominator)))
    return normalize_answer(value)


DECIMAL_IN_TEXT = re.compile(r"\d[.,]\d")   # a decimal number in the statement (train: 160 of 160 non-integer answers follow it)
SANDBOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox.py")
RUN_TIMEOUT = 5           # seconds per program


def extract_program(output):
    """The model's program: the last ```python block of the output, or None."""
    blocks = CODE_BLOCK.findall(output)
    return blocks[-1].strip() if blocks else None


@lru_cache(maxsize=None)
def run_program(code, decimal=None):
    """Canonical answer of a model-written program (run by sandbox.py in its own process), None if it fails or times out.
    Format follows the data: a decimal answer only if the statement has a decimal number (decimal=True);
    decimal=None: only if the program has one, as in safe_eval."""
    if decimal is None:
        decimal = bool(re.search(r"\d\.\d", code))
    try:
        done = subprocess.run([sys.executable, "-I", SANDBOX], input=code, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        if done.returncode:
            return None
        return format_value(Fraction(done.stdout.strip().splitlines()[-1]), decimal)
    except (subprocess.TimeoutExpired, IndexError, ValueError, ZeroDivisionError):
        return None


def prime_factors(n):
    """Set of prime factors of a positive integer (n is a denominator: small)."""
    factors, p = set(), 2
    while p * p <= n:
        while n % p == 0:
            factors.add(p)
            n //= p
        p += 1
    return factors | ({n} if n > 1 else set())


def parse_output(output, parse="answer", statement=None):
    """One output -> extracted text, whether its marker was found, canonical prediction ("" if none).
    parse="program": run the Python block (answer variable); no fallback; the format follows the statement if given.
    parse="tool": execute the expression; if it fails, use a number the model stated after "Відповідь:"
    (not the last number: that is usually an operand of the broken expression)."""
    if parse == "program":
        code = extract_program(output)
        decimal = None if statement is None else bool(DECIMAL_IN_TEXT.search(statement))
        return code or "", code is not None, (run_program(code, decimal) if code else None) or ""
    if parse == "tool":
        expression, has_marker = extract_expression(output)
        pred = safe_eval(expression) if expression else None
        stated, has_answer = extract_answer(output)
        if pred is None and has_answer:
            pred = normalize_answer(stated)
        return expression, has_marker, pred or ""
    extracted, has_marker = extract_answer(output)
    return extracted, has_marker, normalize_answer(extracted) or ""


def majority_vote(preds):
    """Most common non-empty prediction (self-consistency); ties go to the earliest sample; "" if none."""
    counts = Counter(p for p in preds if p)
    return counts.most_common(1)[0][0] if counts else ""


def to_predictions(df, generations, model, strategy, parse="answer"):
    """Predictions table: one row per problem with the (first) raw output, extracted answer or expression,
    the prediction (majority vote when there are several samples) and correctness when df has answers.
    generations: list of dicts from llm.generate."""
    parsed = [[parse_output(o, parse, statement) for o in g["outputs"]] for g, statement in zip(generations, df[TEXT_COL])]
    preds = pd.DataFrame({
        ID_COL: df[ID_COL].to_numpy(), SKILL_COL: df[SKILL_COL].to_numpy(), TEXT_COL: df[TEXT_COL].to_numpy(),
        "model": model, "strategy": strategy, "output": [g["outputs"][0] for g in generations],
        "extracted": [p[0][0] for p in parsed], "has_marker": [p[0][1] for p in parsed],
        "truncated": [g["truncated"] for g in generations], "n_tokens": [g["n_tokens"] for g in generations],
        "samples": ["|".join(s[2] for s in p) for p in parsed],
        "pred": [majority_vote([s[2] for s in p]) for p in parsed],
    })
    if ANSWER_COL in df:
        preds[ANSWER_COL] = df[ANSWER_COL].to_numpy()
        preds["correct"] = preds["pred"] == preds[ANSWER_COL]
    return preds


if __name__ == "__main__":
    answer_cases = {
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
    for output, expected in answer_cases.items():
        assert extract_answer(output) == expected, (output, extract_answer(output), expected)
    # format of executed expressions follows the data: int : 10 -> fraction, decimal operand -> decimal
    eval_cases = {"207 / 10": "207/10", "1.012 / 1000": "0.001012", "988.3 * 1000": "988300", "8.6 + 8.9": "17.5",
                  "17.12 - 1.4": "15.72", "140 // gcd(140, 200)": "7", "lcm(15, 10)": "30", "83 // 3": "27",
                  "193 % 8": "1", "round(599659, -2)": "599700", "round(599650, -2)": "599700",
                  "190 / 25 * 100": "760", "21 * 10": "210", "1 / 3": "1/3", "2 ** 10": "1024", "-(3 - 5)": "2",
                  "1 / 0": None, "__import__('os')": None, "2 ** 1000": None, "x + 1": None, "gcd(1.5, 3)": None,
                  "": None}
    for expression, expected in eval_cases.items():
        assert safe_eval(expression) == expected, (expression, safe_eval(expression), expected)
    expression_cases = {"Треба знайти суму.\nВираз: 268 + 392": ("268 + 392", True),
                        "Вираз: `140 // gcd(140, 200)`": ("140 // gcd(140, 200)", True),
                        "```python\nanswer = 21 × 10\n```": ("21 * 10", False),
                        "не знаю": (None, False)}
    for output, expected in expression_cases.items():
        assert extract_expression(output) == expected, (output, extract_expression(output), expected)
    assert parse_output("Вираз: 2 +", "tool")[2] == ""          # broken expression, no number either
    assert parse_output("Вираз: x\nВідповідь: 5", "tool")[2] == "5"   # fallback to the stated number
    program_cases = {"```python\nanswer = 207 / 10\n```": "207/10", "```python\nanswer = 2.07 * 10\n```": "20.7",
                     "```python\nanswer = sum(x % 3 == 0 for x in [250, 453, 603])\n```": "2",
                     "```python\nanswer = 144 ** 0.5\n```": "12", "```python\nanswer = isqrt(529)\n```": "23",
                     "```python\nimport math\nanswer = math.sqrt(2025)\n```": "45",
                     "```python\nanswer = round(906647, -3)\n```": "907000", "```python\nanswer = round(599650, -2)\n```": "599700",
                     "```python\nfrom math import gcd\nanswer = gcd(12, 18)\n```": "6",
                     "```python\ncount = 0\nfor n in range(1, 10):\n    if n % 2 == 0:\n        count += 1\nanswer = count\n```": "4",
                     "```python\nimport os\nanswer = 1\n```": None, "```python\nanswer = 1 / 0\n```": None,
                     "```python\nanswer = 'abc'\n```": None, "```python\nwhile True:\n    pass\n```": None,
                     "```python\nanswer = [0] * 10 ** 12\n```": None, "```python\nx = 5\n```": None}
    for output, expected in program_cases.items():
        assert parse_output(output, "program")[2] == (expected or ""), (output, parse_output(output, "program"), expected)
    assert parse_output("без коду", "program") == ("", False, "")
    decimal_cases = [("```python\nanswer = 207 / 100 * 10\n```", "Помнож 2,07 на 10.", "20.7"),   # decimal statement: decimal answer
                     ("```python\nanswer = 207 / 10\n```", "Поділи 207 на 10.", "207/10"),         # integer statement: fraction
                     ("```python\nanswer = 7 / 3\n```", "Поділи 2,1 на 0,9.", "7/3"),               # not a finite decimal: stays a fraction
                     ("```python\nanswer = 12 * 5\n```", "Помнож 12 на 5,5.", "60")]
    for output, statement, expected in decimal_cases:
        assert parse_output(output, "program", statement)[2] == expected, (output, statement, expected)
    assert majority_vote(["7", "", "5", "7"]) == "7" and majority_vote(["5", "7"]) == "5" and majority_vote(["", ""]) == ""
    print("prompts.py self-check passed")
