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
# Homework 5 Solution

## 1. Overview

This project implements a self-improving AI analyst for equity research. The objective is to enable an LLM-based analyst to learn a research desk's calculation conventions (house style) from historical questions and their correct answers.

Instead of manually specifying the calculation rules, the system uses an optimizer LLM to analyse the analyst's mistakes, generate revised instructions, and evaluate the revised instructions on a separate check set.

The system follows an iterative improvement process and retains a new version only when it demonstrates a meaningful improvement in check accuracy.

## 2. Agent Architecture and Implementation

### 2.1 Workflow

The self-improving loop consists of the following stages:

```mermaid
flowchart TD
    A["Initial Instructions"] --> B["Evaluate on Check Set"]
    B --> C["Evaluate Current Instructions on Learn Set"]
    C --> D{"Any mistakes?"}
    D -->|No| H["Early Stopping"]
    D -->|Yes| E["Select Diverse Mistakes"]
    E --> F["Optimizer LLM Generates New Instructions"]
    F --> G["Evaluate Candidate on Check Set"]
    G --> I{"Score improves by at least 2 percentage points?"}
    I -->|Yes| J["Keep New Instructions"]
    I -->|No| K["Reject Candidate"]
    J --> L{"Maximum rounds reached?"}
    K --> L
    L -->|No| C
    L -->|Yes| M["Return Best Instructions"]
    H --> M
    M --> N["Evaluate on Test Set"]
```

### 2.2 Error Selection

At each round, the current instructions are evaluated on the 80 questions in `learn.json`.

The system extracts incorrectly answered questions and groups them into six categories:

- Change
- Growth
- Share
- By how much
- Average
- Ratio

To avoid showing the optimizer too many similar mistakes, the selection mechanism initially takes up to two incorrect examples from each category. If fewer than twelve examples have been selected, additional mistakes are included until the limit is reached.

This diverse selection strategy encourages the optimizer to identify general calculation conventions rather than overfitting to a single question type.

### 2.3 Optimizer Prompt

The optimizer uses `llm_creative` with a temperature of 0.8 to generate revised instructions.

Its prompt asks the model to:

1. Identify the mathematical formulas implied by the correct answers.
2. Distinguish absolute changes from percentage changes.
3. Distinguish cumulative growth from annualized growth.
4. Identify the correct numerator and denominator for shares and ratios.
5. Pay attention to signs, units and calculation precision.
6. Preserve useful existing rules unless the evidence supports changing them.

The optimizer must return a complete revised instruction set. It is explicitly instructed to learn general rules rather than memorise company-specific values.

### 2.4 Keep-if-Better Rule

The initial instructions are evaluated on `check.json` to establish a baseline.

Each candidate instruction set is subsequently evaluated on the same check dataset.

A candidate is retained only when:

`Candidate Check Score >= Best Check Score + 2.0 percentage points`

Otherwise, the previous best version is preserved.

This margin reduces the likelihood of accepting a new version based on a small or potentially random improvement.

### 2.5 Stopping Conditions

The loop stops when one of the following conditions is met:

- The maximum number of optimization rounds is reached (5).
- No incorrect answers remain in the learning set.
- No usable mistakes or valid revised instructions are available.

This early-stopping mechanism avoids unnecessary model calls once the current instructions have sufficiently learned the observed conventions.

### 2.6 Answer Generation

The analyst uses `llm` with temperature 0 to answer each question based on the annual-report table, accompanying text and current instructions.

The provided answer format requires JSON output containing a numerical answer. Amounts are expressed in the table's units, while percentages are represented as percentage numbers.

The current implementation uses one LLM call per question.

## 3. Experimental Results

### 3.1 Check Score by Optimization Round

The public desk experiment produced the following results:

| Stage | Learn Score | Check Score | Kept |
|---|---:|---:|---|
| Initial | — | 56.0% | Baseline |
| Round 1 | 57.5% | 78.0% | Yes |
| Round 2 | 77.5% | 92.0% | Yes |
| Round 3 | 97.5% | 98.0% | Yes |
| Round 4 | 100.0% | — | Early stopping |

```mermaid
xychart-beta
    title "Check Accuracy Across Optimization Rounds"
    x-axis ["Initial", "Round 1", "Round 2", "Round 3"]
    y-axis "Accuracy (%)" 0 --> 100
    line [56, 78, 92, 98]
```

The check accuracy improved from 56% to 98% over three accepted optimization rounds.

The first round achieved a 22-percentage-point improvement, followed by improvements of 14 and 6 percentage points.

In Round 4, the learning accuracy reached 100%. Since no further mistakes were available for the optimizer to analyse, the system stopped early.

### 3.2 Final Test Performance

The final instructions were evaluated on the 100 questions in `test.json`.

| Metric | Result |
|---|---:|
| Correct answers | 100 |
| Total questions | 100 |
| Test accuracy | 100.0% |
| Model calls during improvement | 723 |
| Execution time | 5.6 minutes |

The final public test accuracy was 100%, indicating that the learned instructions successfully captured the calculation conventions represented in the Harbour Equity Research dataset.

The improvement process also remained within the assignment's computational constraints, using fewer than 1,500 model calls and completing within 30 minutes.

## 4. Analysis of Learned Instructions

The final `best_instructions.txt` contains 14 calculation rules.

The main conventions identified by the optimizer can be summarised as follows:

| Question type | Learned convention |
|---|---|
| Change | Signed percentage change using the earlier period as the denominator |
| Growth | Compound annual growth rate (CAGR) over multiple years |
| Share | Difference between two percentage shares, expressed in percentage points |
| By how much | Absolute change in the table's stated units |
| Ratio | Use the specified numerator and denominator |
| Average | Use the relevant reported values and calculate their arithmetic average |

The optimizer also identified several additional requirements:

- Use the exact line item and denominator specified in the question.
- Treat parentheses in financial tables as negative values.
- Distinguish basic and diluted earnings per share and their corresponding weighted-average shares.
- Preserve calculation precision and avoid premature rounding.
- Use both the financial table and accompanying notes when identifying relevant values.

An important observation is that the optimizer did not simply learn individual numerical answers. It progressively developed a more comprehensive set of calculation and interpretation rules.

However, these instructions reflect the conventions learned from the public Harbour desk. They should not be treated as universal financial reporting conventions. The main objective of the learning loop is to discover the conventions of whichever desk it receives.

## 5. Remaining Mistakes and Limitations

The final public test produced no incorrect answers. Therefore, there is no actual incorrect test example to report for this particular run.

Nevertheless, a potential limitation is the interpretation of ambiguous financial terminology. For example, a question asking for a change may refer to an absolute difference or a percentage change, depending on the desk's conventions.

Another potential limitation is identifying the correct denominator when annual reports contain several similar subtotals. An incorrect choice of denominator could produce a plausible but inaccurate result.

The optimizer also relies on numerical feedback rather than explicit explanations of the correct formulas. Consequently, some learned rules may be based on patterns in the examples rather than a fully established understanding of the desk's methodology.

The 100% public test accuracy should therefore not be interpreted as evidence that the agent will achieve the same performance on an unseen research desk.

## 6. Reflection: Best Practices for Human-AI Collaboration

I believe an effective partnership between humans and AI should be based on complementarity rather than replacement. AI is particularly useful for repetitive calculations, processing large amounts of information and identifying patterns across examples. However, humans should remain responsible for defining objectives, evaluating assumptions and making final judgments.

This project demonstrated that AI performance can improve through feedback and iterative evaluation. Instead of accepting every response generated by an LLM, the optimizer evaluates its own revised instructions against a separate check dataset. This illustrates the importance of verification and critical assessment when working with AI.

I also believe that people should avoid becoming overly dependent on AI-generated conclusions. Understanding the underlying formulas and reasoning remains important, especially in financial analysis, where an incorrect interpretation can lead to misleading results. AI should therefore be used to improve efficiency and support independent thinking, rather than replace the need to understand the subject.

Finally, building an AI agent has helped me appreciate the importance of designing clear instructions, evaluating performance objectively and recognising the limitations of automated systems. These principles are useful not only when developing AI applications but also in my future work involving financial analysis and technology.

Overall, the best human-AI collaboration combines the efficiency and analytical capabilities of AI with human judgment, domain knowledge and accountability.
