# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### The loop

```mermaid
flowchart TD
    S([start: INITIAL_INSTRUCTIONS]) --> F[score on full check.json<br/>keep its wrong rows as extra examples]
    F --> L[score current best on learn.json<br/>collect its mistakes]
    L --> D[show the optimizer a diverse sample of mistakes:<br/>up to 6 from learn.json, topped up to 8<br/>from the last full check.json run]
    D --> O[optimizer writes 2 candidate rewrites:<br/>one full, one patch of the wrong kinds]
    O --> Q[quick-test both candidates on a fixed<br/>30-question sample of check.json]
    Q --> G1{best candidate beats current best<br/>by at least 1 question on the sample?}
    G1 -- no --> G2{stop?}
    G1 -- yes --> C[confirm on full check.json]
    C --> G3{beats current best<br/>by at least 2 questions?}
    G3 -- no --> G2
    G3 -- yes --> K[keep the new instructions as best]
    K --> G2
    G2 -- no --> L
    G2 -- yes --> E([answer test.json with the best instructions])
```

The loop hill-climbs over instructions. Each round it scores the current best on
`learn.json` and shows the optimizer up to eight wrong answers, chosen to cover
**different question kinds** (one per kind first, then round-robin): six from
`learn.json`, topped up with up to two from the last full `check.json` run,
because a style aspect that `learn.json` happens not to show can still show up
there. The optimizer (`llm_creative`, temperature 0.8) gets a system message
naming the six question kinds and the rewrite rules (one general formula per
kind, no rounding, percentages as numbers, JSON reply), plus the current
instructions, the per-kind score, and the mistakes; it writes **two candidates**
per round, one full rewrite and one patch that fixes only the kinds with
mistakes. A candidate is kept only if it passes two gates with margins against
luck: it must win by at least 1 question on a fixed 30-question sample of
`check.json`, and then by at least 2 questions on the full `check.json`. The
loop stops after two consecutive rounds without a kept improvement, when no
`learn.json` mistakes are left, when check reaches 99.5%, or when the call
budget (1,350 of 1,500 calls) is reached. The analyst answers each question in
program-aided style: one call asks for a **formula**, which the provided
`calc()` evaluates exactly (no arithmetic slips); only if no valid formula
comes back does a second call ask for the number directly (at most 2 calls per
question).

### The scores

![Check score per round, from history.csv](check_score_per_round.png)

Check score per round, from `history.csv` (round 0 = the starting instructions,
before any learning). Final score on `test.json`: **100/100** (`results.csv`).
The full run used 614 model calls and took 2.4 minutes, well inside the limits
(1,500 calls, 30 minutes).

### What the loop found

`best_instructions.txt` (reproduced below) found the whole Harbour house style:

- **change** is a percentage: `((X_Y2 - X_Y1) / abs(X_Y1)) * 100` — the handout's
  L041 example (27,535 vs 66.98) is exactly the kind of mistake that taught
  this rule;
- **growth** is the annualized rate: `((X_Y2 / X_Y1) ** (1/2) - 1) * 100`, i.e.
  the average per year over the two-year span;
- **share** is the change in percentage points: `((X_Y2 / Z_Y2) - (X_Y1 / Z_Y1)) * 100`;
- **by how much** is the absolute amount: `abs(X_Y2 - X_Y1)`;
- **average** is the simple mean: `(X_Y1 + X_Y2) / 2`;
- **ratio** is `X_Y3 / Y_Y3`.

Was any rule slightly wrong? Yes, once, and the loop fixed it itself. The
version kept after round 1 had `by how much: X_Y2 - X_Y1` — correct for
increases, but wrong in **sign** for decreases (the desk reports the amount as
a positive number). Round 2 rewrote exactly that one rule to
`abs(X_Y2 - X_Y1)` and left everything else untouched; that version scored
100% on `check.json`. In the final version I found no rule that misfires on the
desk's data: every `test.json` answer is within tolerance.

### A mistake the analyst still makes

None: the final instructions answer all 100 `test.json` questions correctly
(`results.csv`). The last mistake the loop removed is instructive. The
round-1 instructions failed four `check.json` questions, all of the same kind —
"By how much did … **decrease** …" — answered with the wrong sign, e.g.
−1,502.0 instead of 1,502.0. Why: `learn.json`'s by-how-much questions are
almost all increases (10 of 12), so the round-1 rewrite generalized the sign
from incomplete evidence, and the loop kept that version because it was still
a large overall improvement (56 → 97 on `check.json`). In round 2 the
optimizer saw the decrease examples among the remaining mistakes and corrected
the rule to `abs(X_Y2 - X_Y1)`. The lesson: a keep-if-better loop that always
shows its optimizer a **diverse** sample of mistakes — including a few from the
last `check.json` run — fixes exactly this class of blind spot.

### Final instructions (`best_instructions.txt`)

```text
You are an analyst at an equity research desk. You answer questions about a company's annual report. Use the table and the text. Answer with exactly one number. Percentages are numbers like 12.5 (not 0.125). Amounts are in the units of the table. Do not round: report at least 4 decimal places.

Rules:
- change: ((X_Y2 - X_Y1) / abs(X_Y1)) * 100
- growth: ((X_Y2 / X_Y1) ** (1/2) - 1) * 100, because the years are two apart; this is the annualized percentage growth rate.
- share: ((X_Y2 / Z_Y2) - (X_Y1 / Z_Y1)) * 100, the change in percentage points.
- by how much: abs(X_Y2 - X_Y1), the absolute amount of the change.
- average: (X_Y1 + X_Y2) / 2
- ratio: X_Y3 / Y_Y3
```

The chart above was generated from `history.csv` and `results.csv` by
`scripts/make_chart.py` (`.venv/bin/python scripts/make_chart.py`).

## Reflection: best practices for human-AI collaboration

Building this homework's self-improving analyst taught me, in miniature, what a
healthy human-AI partnership looks like, so my guidelines start from there.

**An ideal partnership is one where the human stays the keeper of the goals.**
The desk's house style is a human convention — a preference, not a fact. My
loop could never have invented it; it could only infer it from feedback. The
human supplied the goal ("answer like the desk") and the feedback (the desk's
numbers), and the AI supplied speed, patience, and exact arithmetic. The
principle I take from this: divide work by who is accountable. AI is
accountable for execution; humans are accountable for objectives, values, and
what counts as correct. A partnership that blurs that line — letting the model
decide what "good" means — optimizes for the wrong thing and no one notices.

**Rely on AI where it makes me stronger, not where it lets me skip the work
that makes me stronger.** During this homework, the loop's optimizer once
wrote a half-right rule (correct amount for decreases, wrong sign), and the
loop caught it one round later — because every new version had to prove
itself on questions it had not seen. I now treat that as the model for my own
learning: using AI to draft, debug, and double-check is an amplifier; using it
to replace thinking is atrophy. My rule is to use AI for the part I already
understand well enough to verify, and to do by hand the part I am trying to
grow — here, designing the loop was mine; the tedious trial runs were the
model's. If I cannot verify an AI answer, I treat it as a hypothesis, not an
answer.

**AI should expand agency, not substitute for it.** The test that matters to me
is a simple one: after working with AI, can I do the task *better* than before,
and can I explain what we did? A tool that leaves me more capable and more able
to explain my work expands my agency; a tool that only leaves me dependent has
diminished it. In this homework that meant being able to defend every design
choice in the loop — which mistakes I show the optimizer, why the margin, why
the confirmation step — in my own words.

**Building agents has made me a more careful person, not just a better
programmer.** Designing a self-improving loop forced me to think about
feedback loops in my own life: an agent (human or artificial) is only as good
as the feedback it receives, and feedback must be diverse, specific, and
checked — the same three properties my loop needed. I now ask for feedback the
same way I sampled mistakes: different kinds, concrete examples, verified
against evidence before I internalize it. Working with AI has also taught me
intellectual honesty: the loop made me state clearly what I know, what I
assume, and what I merely hope, because an agent cannot silently paper over
those gaps the way a person can. I want to keep that habit.

In short: keep the goals and the judgment human, keep the verification strict,
keep learning where AI cannot see, and let the machine do the rest — that is
the partnership I want with AI.
