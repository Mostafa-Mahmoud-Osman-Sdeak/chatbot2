import re

import pandas as pd

MIN_ANSWER_CHARS = 30

_ws = re.compile(r"\s+")


def normalize_key(text: str) -> str:
    return _ws.sub(" ", str(text).strip().lower())


def is_valid_answer(answer: str) -> bool:
    a = str(answer).strip()
    return len(a) >= MIN_ANSWER_CHARS and a not in {".", "-", "?"}


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["question"] = df["question"].fillna("").astype(str).str.strip()
    df["answer"] = df["answer"].fillna("").astype(str).str.strip()
    df["dedupe_key"] = (df["question"] + "||" + df["answer"]).map(normalize_key)
    df["is_duplicate"] = df.duplicated(subset="dedupe_key", keep="first")
    df["is_valid_answer"] = df["answer"].map(is_valid_answer)
    df["reject_reason"] = ""
    df.loc[df["question"] == "", "reject_reason"] = "empty_question"
    df.loc[(df["reject_reason"] == "") & ~df["is_valid_answer"], "reject_reason"] = "invalid_answer"
    df.loc[(df["reject_reason"] == "") & df["is_duplicate"], "reject_reason"] = "duplicate"
    return df


def language_of(text: str) -> str:
    return "ar" if any("؀" <= ch <= "ۿ" for ch in str(text)) else "en"


def detect_languages(df: pd.DataFrame) -> dict:
    counts = {"ar": 0, "en": 0}
    for question, answer in zip(df["question"], df["answer"]):
        counts[language_of(f"{question} {answer}")] += 1
    return counts
