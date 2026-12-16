#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


# This format line is appended to the instructions on the FIRST call of
# answer(). Asking for a formula (instead of a number) means the model never
# does the arithmetic itself: calc() below computes it exactly (PAL, Tutorial
# 9 Part 5), so it cannot slip in a long calculation.
FORMULA_FORMAT = """
Compute the answer as a formula over the numbers in the table (or its notes).
Reply with JSON only: {"formula": "..."}
Use only plain numbers and + - * / ** ( ) round() abs().
The formula must evaluate to ONE number: the answer.
Percentages as a number (12.5 means 12.5%). Do not round to fewer than
4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".

    Step 1 asks for a FORMULA and computes it exactly with the provided
    calc(). Step 2 (only if step 1 produced no number) asks for the answer
    directly, as the starter did. At most 2 model calls per question.
    """
    prompt = item["report"] + "\n\nQUESTION: " + item["question"]
    # Step 1: the formula. parse_json() returns {} when the reply has no
    # {...}, so .get("formula", "") is always safe.
    reply = ask(llm, instructions + "\n" + FORMULA_FORMAT, prompt)
    formula = str(parse_json(reply).get("formula", "")).strip().lstrip("=")
    value = calc(formula)
    if value is not None:
        return value
    # Step 2: fall back to asking for the number itself.
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT, prompt)
    return to_float(parse_json(reply).get("answer"))


# ---------------------------------------------------------------------------
# The self-improving loop (improve) and its helpers.
# ---------------------------------------------------------------------------
#
# The idea (Tutorial 11, Part 3): the optimizer LLM reads the analyst's
# mistakes and rewrites the instructions; a new version is kept only if it
# scores better. All of the loop's design choices are below.


# The six question kinds. The wording is the same for every desk (only the
# answers follow the desk's house style).
KINDS = ("change", "growth", "share", "by how much", "average", "ratio")


def question_kind(question: str) -> str:
    """Which of the six kinds a question is (check the words, in this order,
    because "share ... change" contains both "share" and "change")."""
    q = question.lower()
    if "by how much" in q:
        return "by how much"
    if "growth" in q:
        return "growth"
    if "share" in q:
        return "share"
    if "average" in q:
        return "average"
    if "ratio" in q:
        return "ratio"
    if "change" in q:
        return "change"
    return "other"


def pick_diverse_mistakes(wrong_rows: list[dict], limit: int) -> list[dict]:
    """Pick up to ``limit`` wrong rows, one per kind first, then round-robin.

    The optimizer must see DIFFERENT kinds of mistakes, not ten of the same
    kind: the house style has one rule per kind, and one example of each
    kind is enough to spot it.
    """
    by_kind: dict[str, list[dict]] = {}
    for row in wrong_rows:
        by_kind.setdefault(question_kind(row["question"]), []).append(row)
    picked: list[dict] = []
    while len(picked) < limit:
        added = False
        for rows in by_kind.values():
            if rows:
                picked.append(rows.pop(0))
                added = True
                if len(picked) >= limit:
                    break
        if not added:            # every list is empty
            break
    return picked


def kind_report(rows: list[dict]) -> str:
    """One line for the optimizer: how many of each kind the analyst got
    right, e.g. "change: 7/17, growth: 15/16, ..."."""
    per_kind: dict[str, list[int]] = {}
    for row in rows:
        per_kind.setdefault(question_kind(row["question"]),
                            []).append(row["correct"])
    parts = []
    for kind in KINDS:
        scores = per_kind.get(kind)
        if scores:
            parts.append(f"{kind}: {sum(scores)}/{len(scores)}")
    return ", ".join(parts)


# The optimizer's system message: what a rewrite must look like.
OPTIMIZER_SYSTEM = """You improve the written instructions of an LLM analyst at an equity research desk. The analyst answers questions about a company's annual-report table; every answer is ONE number.

The desk has a "house style" that is not written down: different desks answer the same question differently ("the change in X" can be an amount for one desk and a percentage for another). Infer the house style from the example mistakes below and write general rules, one per question kind. The wording of the questions is always the same:

  change:      "What was the change in X from Y1 to Y2?"
  growth:      "What was the growth in X from Y1 to Y2?" (two years apart)
  share:       "How did X as a share of Z change from Y1 to Y2?"
  by how much: "By how much did X increase from Y1 to Y2?"
  average:     "What was the average X over Y1 and Y2?"
  ratio:       "What was the ratio of X to Y in Y3?"

Rules for the new instructions:
- One short rule per kind, with the exact formula written over the numbers of the table (use only + - * / ** ( ) round() abs()). The analyst computes the formula exactly with a calculator, so do NOT round: never fewer than 4 decimals.
- Percentages are numbers like 12.5 (not 0.125). Amounts are in the units of the table.
- General rules only: no company names, no specific line items.
- Change rules only for the kinds whose mistakes are shown; keep every other rule exactly as it is.
- If two formulas fit the numbers of a mistake, keep the one that reproduces the CORRECT answer.
- Write the COMPLETE new instructions (the analyst sees no other text).

Reply with JSON only: {"instructions": "<the complete new instructions>", "reasoning": "<one short line>"}"""


def optimizer_user_prompt(mode: str, instructions: str, learn_acc: float,
                          kind_line: str, mistakes: list[dict],
                          wrong_kinds: list[str]) -> str:
    """The user message for one optimizer call: the current version, its
    score, and a diverse sample of its mistakes.

    mode "full" asks for a full rewrite; mode "patch" asks to fix only the
    kinds that are wrong and leave every other rule untouched.
    """
    parts = [f"Current instructions of the analyst:\n{instructions}",
             f"\nIts score on the practice set: {learn_acc:.0f}% "
             f"({kind_line})."]
    if mode == "patch":
        parts.append(f"\nThe rules for these kinds are wrong: "
                     f"{', '.join(wrong_kinds)}. Rewrite ONLY the rules for "
                     f"these kinds and keep every other rule of the current "
                     f"instructions exactly as it is.")
    else:
        parts.append("\nWrite the complete new instructions.")
    if mistakes:
        parts.append("\nExample mistakes (the analyst's answer vs the desk's "
                     "correct answer):\n"
                     + "\n\n".join(mistake_text(r) for r in mistakes))
    return "\n".join(parts)


def ask_optimizer(llm_creative: Any, user_prompt: str) -> str:
    """One optimizer call; returns the new instructions ('' if it failed)."""
    data = parse_json(ask(llm_creative, OPTIMIZER_SYSTEM, user_prompt))
    return str(data.get("instructions", "")).strip()


# Tuning knobs of the loop (all small, explained next to each).
QUICK_SIZE = 30                # size of the fixed check.json sample for
                               # quick candidate tests (scoring 30 questions
                               # is much cheaper than 100)
QUICK_MARGIN = 100.0 / QUICK_SIZE      # a candidate must win by 1 question
                               # out of 30 on the sample (a loose gate: the
                               # strict gate below protects against luck)
FULL_MARGIN = 2.0              # and by 2 percentage points (= 2 questions)
                               # on full check.json
MISTAKE_LIMIT = 8              # mistakes shown to the optimizer per round
LEARN_MISTAKES = 6             # of these, at most this many come from
                               # learn.json; the rest come from the last
                               # full check.json run (a style aspect that
                               # learn.json happens not to show, e.g. a
                               # "decrease" question, may still be there)
BUDGET_CAP = 1350              # stop opening new steps after this many calls
                               # (the models return empty replies after 1500)


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    Each round: score the current best on learn.json, show a diverse sample
    of its mistakes to the optimizer (llm_creative), which writes new
    instructions; two candidate rewrites are tested on a small fixed sample
    of check.json, and the better one is confirmed on the FULL check.json
    and kept only if it wins by a margin (keep-if-better).

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    # A FIXED sample of check.json (same questions every round, so scores
    # are comparable). Candidates are compared on it first; only the
    # best-looking one pays for a full check.json run.
    sample = random.Random(2024).sample(check, QUICK_SIZE)

    # The starting point: INITIAL_INSTRUCTIONS, scored on both sets.
    best = INITIAL_INSTRUCTIONS
    best_full, init_rows = score(llm, best, check)    # 100 calls
    check_wrong = [r for r in init_rows if not r["correct"]]
    best_quick, _ = score(llm, best, sample)  # 30 calls
    history: list[dict] = [{"round": 0, "check_score": round(best_full, 1),
                            "kept": False, "evaluated": "check",
                            "note": "starting instructions (no learning)",
                            "instructions": best}]

    rounds_without_keep = 0
    for rnd in range(1, max_rounds + 1):
        if llm.calls() > BUDGET_CAP:
            print(f"  (stopping: call budget reached, {llm.calls()} calls)")
            break

        # Step 1: where does the current best fail? (80 calls)
        learn_acc, rows = score(llm, best, learn)
        wrong = [row for row in rows if not row["correct"]]
        if not wrong:
            history.append({"round": rnd, "learn_score": round(learn_acc, 1),
                            "kept": False, "note": "no mistakes left"})
            break

        # Step 2: show a diverse sample of the mistakes to the optimizer.
        # Learn.json's mistakes come first; if there are fewer than
        # MISTAKE_LIMIT, top up with diverse mistakes from the last full
        # check.json run (different questions, different kinds, same desk).
        mistakes = pick_diverse_mistakes(wrong, LEARN_MISTAKES)
        shown = {row["id"] for row in mistakes}
        for row in pick_diverse_mistakes(check_wrong, MISTAKE_LIMIT):
            if row["id"] not in shown and len(mistakes) < MISTAKE_LIMIT:
                mistakes.append(row)
                shown.add(row["id"])
        # Two different prompts -> two candidate rewrites (2 calls).
        kind_line = kind_report(rows)
        wrong_kinds = sorted({question_kind(r["question"]) for r in wrong})
        cand_a = ask_optimizer(llm_creative, optimizer_user_prompt(
            "full", best, learn_acc, kind_line, mistakes, wrong_kinds))
        cand_b = ask_optimizer(llm_creative, optimizer_user_prompt(
            "patch", best, learn_acc, kind_line, mistakes, wrong_kinds))
        candidates = []
        for cand in (cand_a, cand_b):
            if cand and cand not in candidates:   # skip empty / duplicates
                candidates.append(cand)
        if not candidates:
            history.append({"round": rnd, "learn_score": round(learn_acc, 1),
                            "kept": False, "note": "optimizer produced nothing"})
            rounds_without_keep += 1
            if rounds_without_keep >= 2:
                break
            continue

        # Step 3: quick-test every candidate on the sample (30 calls each);
        # the best-looking one goes to the confirmation step.
        quick_scores = []
        for cand in candidates:
            quick_acc, _ = score(llm, cand, sample)
            quick_scores.append((quick_acc, cand))
        new_quick, candidate = max(quick_scores)

        # Step 4: keep the candidate only if it is better, with a margin so
        # a lucky version (better by 1 question out of 30) does not count.
        kept = False
        evaluated = "sample"
        new_full = best_full
        if new_quick >= best_quick + QUICK_MARGIN:
            if llm.calls() + 110 <= 1440:
                # Confirm on the FULL check.json (100 calls). Keep the
                # wrong rows: they are extra examples for the next round.
                new_full, confirm_rows = score(llm, candidate, check)
                check_wrong = [r for r in confirm_rows if not r["correct"]]
                evaluated = "check"
                if new_full >= best_full + FULL_MARGIN:
                    best, best_full, best_quick = candidate, new_full, new_quick
                    kept = True
            else:
                # Almost out of calls: trust the sample and keep.
                best, best_quick = candidate, new_quick
                kept = True

        history.append({"round": rnd, "learn_score": round(learn_acc, 1),
                        "learn_wrong": len(wrong), "kind_scores": kind_line,
                        "quick_score": round(new_quick, 1),
                        "check_score": round(new_full, 1),
                        "evaluated": evaluated, "kept": kept,
                        "instructions": candidate})
        if evaluated == "check":
            print(f"  round {rnd}: learn {learn_acc:.0f}%, "
                  f"candidate check {new_full:.0f}% -> kept={kept}")
        else:
            print(f"  round {rnd}: learn {learn_acc:.0f}%, "
                  f"candidate sample {new_quick:.0f}% (no confirm) "
                  f"-> kept={kept}")

        rounds_without_keep = 0 if kept else rounds_without_keep + 1
        if rounds_without_keep >= 2 or best_full >= 99.5:
            break
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
