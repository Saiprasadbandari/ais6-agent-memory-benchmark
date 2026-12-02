# AIS 6 – Task 1: Summarization as Memory (S2)

**Owner:** Sai Prasad Bandari · **Team:** AIS 6 (memory management for long-running LLM agents) · **Advisor:** Alaa Bakhti

**Question:** when a ~115k-token chat history must fit an 8k-token budget, which summarization method keeps the information needed to answer correctly, and at what cost in tokens and time?

| Method | What it does |
|---|---|
| Truncation (reference) | Keep only the latest 8k tokens, word for word |
| (a) One-shot | Summarize the whole history (≈4 windows of 30k, then merge) |
| (b) Recursive | Running summary: `summary = summarize(previous summary + next 16k chunk)` |
| (c) Summary + recent | 4k summary of the older part + the latest 4k word for word |

Setup: Qwen2.5-7B-Instruct (4-bit) as summarizer and reader · LongMemEval-S (Wu et al., 2025) · GPT-4o-mini judge · 95% bootstrap CIs and McNemar tests · lost-vs-ignored error analysis.

## Status (2 Dec 2026)

| Part | Status |
|---|---|
| Design (question, hypothesis, variants, metrics) — `docs/AIS 6 - Modeling Tasks.pdf` | Done |
| Real LongMemEval-S profiled (500 questions, median ~115k tokens) | Done |
| Truncation baseline on real data — `results/task1_truncation_baseline_real.json` | Done: all evidence kept for 4.0% of answerable questions at 8k; 0 of 121 multi-session |
| Truncation + 3 summarizers (`src/summarization.py`), judge prompts, statistics | Implemented; tested with a stub model |
| Live demo on real data (`demo_task1.py`) | Done |
| Connect Qwen (`generate_fn`) and GPT-4o-mini judge; run loop; real 100-question subset | Next |
| 10-question pilot, full runs, accuracy, lost-vs-ignored | Not started |

No model has been run yet, so this branch contains **no accuracy results**. Token counts in the baseline are estimated as characters ÷ 4.313 (calibrated to the paper's ~115k mean); exact Qwen counts come with the pilot.

## Run the demo

```bash
pip install -r requirements.txt   # only needed later for the model; the demo uses the standard library
python3 demo_task1.py             # downloads LongMemEval-S (~277 MB) on first run
```

It prints (1) the dataset profile, (2) the truncation evidence-survival table at 4k/8k/16k/32k, and (3) one real question run through truncation and the three summarizers with a **stub model** (number of model calls and tokens needed).

## Files

- `src/summarization.py` — truncation and the three summarization variants
- `src/config.py` — budgets, seed, fixed summary prompts
- `src/reader.py` — loads Qwen2.5-7B-Instruct in 4-bit (YaRN above 32k)
- `src/judge.py` — LongMemEval-style judge prompt and lost-vs-ignored check
- `src/metrics.py` — bootstrap CI and paired McNemar test
- `src/data_loader.py` — session formatting, evidence extraction, stratified sampling
- `demo_task1.py` — live demo on the real data
