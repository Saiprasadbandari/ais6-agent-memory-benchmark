"""Task 1 (Sai) - live demo for Modeling Task Defense 1.

What it shows, on the REAL LongMemEval-S data (no GPU needed):
  1. Dataset profile (500 questions, history length, question types)
  2. Truncation baseline: share of answerable questions whose labeled evidence
     survives when we keep only the latest N tokens (4k / 8k / 16k / 32k)
  3. One real question run through truncation + the 3 summarizers from
     src/summarization.py. The model is a STUB (no Qwen yet): it only shows that
     the pipeline runs and how many model calls / tokens each variant needs.

Run:  python3 demo_task1.py            (downloads ~277 MB the first time)
Token counts are estimated as characters / 4.313 (calibrated to the paper's ~115k mean).
"""

import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.summarization import (  # noqa: E402
    summarize_hybrid_with_recent,
    summarize_one_shot,
    summarize_recursive,
    truncate_latest_tokens,
)

URL = ("https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
       "resolve/main/longmemeval_s_cleaned.json")
DATA = ROOT / "data" / "raw" / "longmemeval_s_cleaned.json"
CHARS_PER_TOKEN = 4.313
BUDGETS = [4096, 8192, 16384, 32768]
TYPES = ["single-session-user", "single-session-assistant", "single-session-preference",
         "multi-session", "temporal-reasoning", "knowledge-update"]


def tok(text: str) -> int:
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def line(char="-", n=78):
    print(char * n)


def download():
    if DATA.exists() and DATA.stat().st_size > 200_000_000:
        return
    DATA.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading LongMemEval-S (~277 MB) to {DATA} ...")

    def hook(blocks, bsize, total):
        if total > 0 and blocks % 400 == 0:
            print(f"  {min(100, blocks * bsize * 100 // total):3d}%", end="\r", flush=True)

    urllib.request.urlretrieve(URL, DATA, hook)
    print("  done.          ")


def parse_date(s: str) -> datetime:
    # e.g. "2023/05/20 (Sat) 02:21"
    try:
        return datetime.strptime(s.split(" (")[0] + " " + s.split(") ")[-1], "%Y/%m/%d %H:%M")
    except Exception:
        return datetime.min


def chronological(item):
    idx = list(range(len(item["haystack_sessions"])))
    idx.sort(key=lambda i: (parse_date(item["haystack_dates"][i]), i))
    return idx


def session_text(item, i) -> str:
    header = f"--- Session ({item['haystack_dates'][i]}) ---\n"
    turns = "".join(f"{t['role']}: {t['content']}\n" for t in item["haystack_sessions"][i])
    return header + turns


def evidence_positions(item):
    """Return (total_chars, [char offset of each evidence turn]) in chronological order."""
    pos, ev = 0, []
    for i in chronological(item):
        pos += len(f"--- Session ({item['haystack_dates'][i]}) ---\n")
        for t in item["haystack_sessions"][i]:
            if t.get("has_answer"):
                ev.append(pos)
            pos += len(t["role"]) + 2 + len(t["content"]) + 1
    return pos, ev


def main():
    download()
    print("Loading ...")
    data = json.loads(DATA.read_text(encoding="utf-8"))

    # 1. Profile ---------------------------------------------------------------
    line("=")
    print("1) DATASET PROFILE - LongMemEval-S (real data)")
    line("=")
    rows = []
    for it in data:
        total, ev = evidence_positions(it)
        rows.append({"type": it["question_type"], "abs": it["question_id"].endswith("_abs"),
                     "total": total, "ev": ev, "nsess": len(it["haystack_sessions"])})
    toks = sorted(r["total"] / CHARS_PER_TOKEN for r in rows)
    print(f"Questions: {len(rows)}  (answerable {sum(not r['abs'] for r in rows)}, "
          f"abstention {sum(r['abs'] for r in rows)})")
    print(f"History length (tokens, est.): median {toks[len(toks)//2]:,.0f}  "
          f"min {toks[0]:,.0f}  max {toks[-1]:,.0f}")
    print(f"Sessions per history: mean {sum(r['nsess'] for r in rows)/len(rows):.1f}")
    print(f"Compression needed for an 8k budget: ~{toks[len(toks)//2]/8192:.0f}x")

    # 2. Truncation baseline ---------------------------------------------------
    line("=")
    print("2) TRUNCATION BASELINE - is all the evidence inside the latest N tokens?")
    line("=")
    ans = [r for r in rows if not r["abs"] and r["ev"]]

    def kept(r, b):  # all evidence turns start inside the last b tokens
        return r["total"] - min(r["ev"]) <= b * CHARS_PER_TOKEN

    print(f"{'Question type':28s}{'n':>5s}" + "".join(f"{b//1024:>8d}k" for b in BUDGETS))
    for t in TYPES + ["ALL"]:
        grp = ans if t == "ALL" else [r for r in ans if r["type"] == t]
        if not grp:
            continue
        cells = "".join(f"{100*sum(kept(r, b) for r in grp)/len(grp):8.1f}%" for b in BUDGETS)
        print(f"{t:28s}{len(grp):5d}{cells}")
    print("-> At 8k, truncation keeps all the evidence for only a few % of questions.")

    # 3. One real question through the pipeline -------------------------------
    line("=")
    print("3) PIPELINE ON ONE REAL QUESTION  (model = STUB, Qwen not connected yet)")
    line("=")
    item = next((x for x in data if x["question_id"] == "e47becba"), data[0])
    sessions = [session_text(item, i) for i in chronological(item)]
    ev_texts = [t["content"] for s in item["haystack_sessions"] for t in s if t.get("has_answer")]
    print(f"Question: {item['question']}")
    print(f"Gold answer: {item['answer']}   |  history: {len(sessions)} sessions, "
          f"~{tok(''.join(sessions)):,} tokens")

    calls = []

    def stub_generate(prompt: str, budget: int) -> str:
        """Placeholder for Qwen2.5-7B: records the call, returns a dummy summary."""
        calls.append(tok(prompt))
        return f"[STUB SUMMARY of a {tok(prompt):,}-token input]"

    r = truncate_latest_tokens(sessions, tok, 8192)
    survived = any(e[:80] in r.context_text for e in ev_texts)
    print(f"\n{'Variant':28s}{'model calls':>12s}{'build input tok':>17s}{'memory tok':>12s}")
    print(f"{'Truncation (8k reference)':28s}{0:>12d}{0:>17,d}{r.memory_tokens:>12,d}"
          f"   evidence kept: {'YES' if survived else 'NO'}")
    for name, fn in [("(a) One-shot", summarize_one_shot), ("(b) Recursive", summarize_recursive),
                     ("(c) Summary + recent", summarize_hybrid_with_recent)]:
        calls.clear()
        res = fn(sessions, stub_generate, tok, 8192)
        print(f"{name:28s}{res.num_model_calls:>12d}{res.build_tokens_used:>17,d}{'(stub)':>12s}")
    print("\nNext step: replace stub_generate with Qwen2.5-7B (src/reader.py), answer the")
    print("question, score it with the GPT-4o-mini judge, and run a 10-question pilot.")


if __name__ == "__main__":
    main()
