"""Shared helpers for all HW4 notebooks: data location, fixed validation split, answer format, submission checks."""
import glob
import json
import math
import os
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_SIZE = 0.20          # ~305 of 1,526 train rows, ~10 per skill
ID_COL, SKILL_COL, TEXT_COL, ANSWER_COL = "id", "skill", "statement", "answer"
FALLBACK_ANSWER = "0"    # written when the model gives no answer
COLORS = {"gemma": "tab:purple", "mamay": "tab:green", "finetuned": "tab:red", "teacher": "tab:orange"}   # same color per model in every chart

JSON_COLS = ["steps", "hints", "typical_errors"]   # stored as JSON strings in train.csv

ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ   # set by Kaggle only (Colab images may also have /kaggle)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK_DIR = "/kaggle/working" if ON_KAGGLE else REPO_ROOT   # locally: images/ and outputs/ of the repo
STR_COLS = {ID_COL: str, ANSWER_COL: str}   # ids like "749339" and answers like "3.5" stay exact strings
PRED_STR_COLS = {**STR_COLS, "pred": str, "extracted": str, "samples": str, "output": str}   # saved predictions


def find_data_dir():
    """Competition files: attached as Kaggle input, or data/ of the repo locally (download_data.sh)."""
    found = sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True))
    found += glob.glob(os.path.join(REPO_ROOT, "data", "train.csv"))
    if not found:
        raise FileNotFoundError("train.csv not found: attach the competition data or run download_data.sh")
    return os.path.dirname(found[0])


def load_data(data_dir=None):
    """train, test and sample_submission DataFrames; ids and answers read as strings, JSON columns parsed.
    If sample_submission.csv is not in the data, it is built from the test ids in test.csv order."""
    data_dir = data_dir or find_data_dir()
    train = pd.read_csv(os.path.join(data_dir, "train.csv"), dtype=STR_COLS, keep_default_na=False)
    test = pd.read_csv(os.path.join(data_dir, "test.csv"), dtype=STR_COLS, keep_default_na=False)
    for col in JSON_COLS:
        train[col] = train[col].map(json.loads)
    sample_path = os.path.join(data_dir, "sample_submission.csv")
    if os.path.exists(sample_path):
        sample = pd.read_csv(sample_path, dtype=STR_COLS)
    else:
        sample = pd.DataFrame({ID_COL: test[ID_COL], ANSWER_COL: FALLBACK_ANSWER})
    return train, test, sample


def split_train_val(train, seed=SEED, val_size=VAL_SIZE):
    """Fixed split stratified by skill. Deterministic for a given seed,
    so every notebook gets exactly the same validation rows."""
    _, val_part = train_test_split(train, test_size=val_size, stratify=train[SKILL_COL], random_state=seed)
    is_val = train[ID_COL].isin(set(val_part[ID_COL]))
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def normalize_answer(value):
    """Canonical answer string or None if value is not a number.
    Integer -> "1220", decimal -> "17.7" (dot, no trailing zeros), fraction -> "9/10" (lowest terms).
    Only rewrites the format of a number the model gave; keeps its type (a decimal stays a decimal)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        value = repr(round(value, 9))        # 0.1 + 0.2 -> "0.3"
    text = re.sub(r"\s", "", str(value)).replace("−", "-").replace(",", ".").rstrip(".")
    try:
        if "/" in text:
            num, den = text.split("/")
            return str(Fraction(num) / Fraction(den))
        number = Decimal(text)
    except (ValueError, ZeroDivisionError, InvalidOperation):
        return None
    if not number.is_finite():
        return None
    number = number.normalize()
    return str(int(number)) if number == number.to_integral_value() else format(number, "f")


def typical_errors_table(train):
    """One row per typical error: problem_id, skill, correct answer, error_id, wrong value, explanation."""
    errors = (train[[ID_COL, SKILL_COL, ANSWER_COL, "typical_errors"]]
              .rename(columns={ID_COL: "problem_id"}).explode("typical_errors").reset_index(drop=True))
    details = pd.json_normalize(errors["typical_errors"]).rename(columns={"id": "error_id"})
    return pd.concat([errors.drop(columns="typical_errors"), details], axis=1)


# Error categories, checked in this order (04_error_analysis)
ERROR_CATEGORIES = ["no answer", "truncated", "format", "typical error", "decimal shift", "arithmetic slip", "other"]
SLIP_TOLERANCE = Fraction(1, 10)   # arithmetic slip: relative error up to 10% ...
SLIP_DIGITS = 2                    # ... or an integer of the same length with at most 2 wrong digits
SLIP_MIN_LENGTH = 3                # ... and at least 3 digits (column arithmetic; 1-digit answers are not slips)


def as_number(text):
    """Exact value of a canonical answer string, or None."""
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def error_category(answer, pred, truncated, typical_values):
    """Why a wrong prediction is wrong: no answer, output cut at max_tokens, right value in another format,
    one of the problem's typical (student) errors, decimal point / zeros shifted (x10^k), arithmetic slip
    (close value, or the same number of digits with 1-2 wrong ones, as in column arithmetic), other."""
    if not pred:
        return "no answer"
    if truncated:
        return "truncated"
    right, got = as_number(answer), as_number(pred)
    if got is None or right is None:
        return "other"
    if got == right:
        return "format"
    if pred in typical_values:
        return "typical error"
    if right and got and any(got == right * Fraction(10) ** k for k in range(-6, 7) if k):
        return "decimal shift"
    if right and abs(got - right) <= SLIP_TOLERANCE * abs(right):
        return "arithmetic slip"
    if got.denominator == right.denominator == 1 and (got < 0) == (right < 0):
        a, b = str(abs(got.numerator)), str(abs(right.numerator))
        if len(a) == len(b) >= SLIP_MIN_LENGTH and sum(x != y for x, y in zip(a, b)) <= SLIP_DIGITS:
            return "arithmetic slip"
    return "other"


def answer_type(answer):
    """Type of a canonical answer: "fraction", "decimal" or "integer"."""
    if "/" in answer:
        return "fraction"
    return "decimal" if "." in answer else "integer"


def accuracy_by(df, group_col, correct_col="correct"):
    """Accuracy per group (e.g. skill) with group size, weakest first."""
    return (df.groupby(group_col)[correct_col]
              .agg(n="size", accuracy="mean")
              .round(3).sort_values("accuracy"))


def save_submission(test_ids, answers, sample, path):
    """Normalize answers, align to sample_submission order, fill missing with FALLBACK_ANSWER, validate, save."""
    canonical = [normalize_answer(a) or FALLBACK_ANSWER for a in answers]
    by_id = pd.Series(canonical, index=list(test_ids))
    sub = pd.DataFrame({ID_COL: sample[ID_COL], ANSWER_COL: sample[ID_COL].map(by_id).fillna(FALLBACK_ANSWER)})
    assert len(sub) == len(sample) and sub[ID_COL].is_unique, "ids do not match sample_submission"
    assert (sub[ANSWER_COL].map(normalize_answer) == sub[ANSWER_COL]).all(), "non-canonical answers"
    n_missing = (~sample[ID_COL].isin(by_id.index)).sum()
    if n_missing:
        print(f"warning: {n_missing} ids without a prediction, filled with {FALLBACK_ANSWER}")
    sub.to_csv(path, index=False)
    return sub


def save_fig(name):
    """Save the current matplotlib figure to WORK_DIR/images (download it for the report) and show it."""
    import matplotlib.pyplot as plt
    img_dir = os.path.join(WORK_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, name), dpi=150, bbox_inches="tight")
    plt.show()


def save_output(df, filename):
    """Write a table to WORK_DIR/outputs/filename for later notebooks (find it there with find_outputs)."""
    out_dir = os.path.join(WORK_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    df.to_csv(path, index=False)
    return path


def save_preds(df, name, split):
    """Write outputs/{split}_preds_{name}.csv (id, raw model output, predicted answer, ...) for later notebooks."""
    return save_output(df, f"{split}_preds_{name}.csv")


def download_kaggle_inputs(repo_dir, competition, kernels=()):
    """Outside Kaggle (Colab): competition files into repo_dir/data, CSV outputs of earlier Kaggle runs into
    repo_dir/outputs, with the Kaggle CLI (KAGGLE_API_TOKEN in the environment)."""
    import shutil
    import subprocess
    import zipfile
    subprocess.run(["kaggle", "competitions", "download", "-c", competition, "-p", f"{repo_dir}/data", "-q"], check=True)
    for archive in glob.glob(f"{repo_dir}/data/*.zip"):
        zipfile.ZipFile(archive).extractall(f"{repo_dir}/data")
    os.makedirs(f"{repo_dir}/outputs", exist_ok=True)
    for kernel in kernels:
        subprocess.run(["kaggle", "kernels", "output", kernel, "-p", "/tmp/kaggle_outputs", "-q"], check=True)
    for csv in glob.glob("/tmp/kaggle_outputs/outputs/*.csv"):
        shutil.copy(csv, f"{repo_dir}/outputs/")
    print(f"data: {sorted(os.listdir(f'{repo_dir}/data'))} | outputs: {len(os.listdir(f'{repo_dir}/outputs'))} files")


def find_outputs(pattern):
    """Files written by earlier notebooks: attached as Kaggle input (notebook output) or in this session."""
    found = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    found += glob.glob(os.path.join(WORK_DIR, "outputs", pattern))
    return sorted(set(found))


def load_preds(name, split):
    """Predictions saved by save_preds, ids and answers as strings."""
    paths = find_outputs(f"{split}_preds_{name}.csv")
    if not paths:
        raise FileNotFoundError(f"{split}_preds_{name}.csv not found: attach the notebook output as Kaggle input")
    return pd.read_csv(paths[0], dtype=PRED_STR_COLS, keep_default_na=False)


def load_all_preds(split, ids):
    """All saved predictions of earlier notebooks that cover exactly these ids, in one table
    (one row per model, strategy, problem; a run saved twice, e.g. 02 baseline and 03 cot, is kept once)."""
    tables = [pd.read_csv(path, dtype=PRED_STR_COLS, keep_default_na=False)
              for path in find_outputs(f"{split}_preds_*.csv")]
    complete = [t for t in tables if len(t) == len(ids) and set(t[ID_COL]) == set(ids)]
    if not complete:
        raise FileNotFoundError(f"no complete {split} predictions found: attach the outputs of 02 and 03")
    return pd.concat(complete, ignore_index=True).drop_duplicates(["model", "strategy", ID_COL]).reset_index(drop=True)


def load_complete_preds(name, split, ids):
    """Saved predictions for exactly these ids (a full earlier run), else None (e.g. only a quick run was saved)."""
    if not find_outputs(f"{split}_preds_{name}.csv"):
        return None
    preds = load_preds(name, split)
    return preds if set(preds[ID_COL]) == set(ids) and len(preds) == len(ids) else None


if __name__ == "__main__":
    cases = {"1220": "1220", "1 220": "1220", "17,7": "17.7", "3.50": "3.5", "3.0": "3", "3/6": "1/2",
             "4/2": "2", "3/-6": "-1/2", "1.5/2": "3/4", "1/2/3": None, "−5": "-5", "12.": "12", Fraction(9, 10): "9/10", 0.1 + 0.2: "0.3",
             7: "7", "abc": None, "1/0": None, "": None}
    for raw, expected in cases.items():
        assert normalize_answer(raw) == expected, (raw, normalize_answer(raw), expected)
    print("normalize_answer: ok")
    error_cases = [(("207/10", "20.7", False, set()), "format"), (("7", "", False, set()), "no answer"),
                   (("7", "14", True, set()), "truncated"), (("7", "14", False, {"14"}), "typical error"),
                   (("0.001012", "0.01012", False, set()), "decimal shift"), (("12.3", "11.3", False, set()), "arithmetic slip"),
                   (("1552", "8547", False, set()), "other"), (("0", "5", False, set()), "other"),
                   (("406", "356", False, set()), "arithmetic slip"), (("227", "-265", False, set()), "other"),
                   (("12", "1/4", False, set()), "other")]
    for args, expected in error_cases:
        assert error_category(*args) == expected, (args, error_category(*args), expected)
    print("error_category: ok")
