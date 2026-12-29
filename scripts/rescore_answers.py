"""Rescore the merged results, separating answers that name an option from answers that don't.

Why: the answer-extraction step must output a letter (constrained JSON, no "none"), so an answer
that never chose an option still gets one, almost always "a". This script keeps the normal score
for answers that name an option by letter, and has those that don't judged by readers (e.g. two
chat assistants) for which option, if any, the answer semantically implies.

    # 1. write blinded labeling batches (no correct answer, no method name)
    python scripts/rescore_answers.py export
    # 2. paste each batch into the judges' chats, save their replies as
    #    results/labeling/labels_<judge>/<anything>.txt  (e.g. labels_claude/, labels_gemini/)
    # 3. rescore
    python scripts/rescore_answers.py score

Run it with the project environment (.venv), which has the claimsqa loader for the answer key.

Categories per answer:
  letter   the free answer names exactly one option by letter ("B. no", "Answer: C. maybe",
           "the answer is D", "... is A. Silvery plaques ..."). Scored with that letter; the few
           cases where the pipeline's extraction read another letter are listed in summary.md.
  implied  no letter, the judges agree the answer implies option X. Scored with X.
  none     no letter, the judges agree the answer implies no option. Scored wrong.
  disputed no letter, the judges disagree (or a label is missing). Scored wrong in the main
           (consensus) score; each judge's own score is reported too.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RESULTS = ROOT / "results"
LABEL_DIR = RESULTS / "labeling"
OUT_DIR = RESULTS / "rescored"
DATASETS = ("medqa", "pubmedqa", "mmlu")

# ---------------------------------------------------------------- answer parsing

_START = re.compile(r"^\s*(?:answer\s*:\s*)?\(?([A-J])\)?[\.\):](?=\s|$)", re.I)
_ANSWER_IS = re.compile(r"\b(?:answer|choice)\s*(?:is|would be|:)\s*\(?([A-J])\)?(?=[\.\),:;\s]|$)")


def options_of(prompt: str) -> dict[str, str]:
    """The options exactly as the model saw them (letters of this ordering)."""
    m = re.search(r"Answer Options:(.*)$", prompt, re.S)
    return dict(re.findall(r"(?m)^\s*([A-J])\. (.+?)\s*$", m.group(1))) if m else {}


def stated_letter(text: str, options: dict[str, str]) -> tuple[str | None, str | None]:
    """The option letter the answer names explicitly, and which rule found it.

    An answer that starts with a letter ("B. no", "Answer: C. maybe") keeps it. Otherwise every
    explicit mention counts: "the answer is D", or a letter followed by that option's own
    text ("... is A. Silvery plaques ..."). Exactly one distinct letter -> that letter; several
    (e.g. the options list repeated, or "the answer is B ... the answer is A") -> None, so the
    answer goes to the judges like one without a letter."""
    text = text or ""
    m = _START.search(text)
    if m and m.group(1).upper() in options:
        return m.group(1).upper(), "start"
    found: dict[str, str] = {}
    for k, v in options.items():   # letter + its own option text
        head = re.escape(v.strip()[:25])
        if re.search(rf"(?<![A-Za-z])(?-i:{k})[\.\):]\s*{head}", text, re.I):
            found.setdefault(k, "letter+text")
    for m in _ANSWER_IS.finditer(text):
        if m.group(1).upper() in options:
            found.setdefault(m.group(1).upper(), "answer-is")
    if len(found) == 1:
        k, rule = next(iter(found.items()))
        return k, rule
    return None, None


# ---------------------------------------------------------------- data

def load_rows() -> list[dict]:
    rows = []
    for d in sorted(p for p in RESULTS.iterdir() if (p / "scored.jsonl").is_file()):
        with open(d / "scored.jsonl", encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise SystemExit(f"no <run>/scored.jsonl found under {RESULTS}")
    return rows


def find_data_dir(given: str | None) -> Path:
    cands = [Path(given)] if given else [ROOT / "data", ROOT / "data/claimsqa_ground_truth/data"]
    for c in cands:
        if (c / "datasets" / "benchmark.json").is_file():
            return c
    raise SystemExit("answer key not found: put benchmark.json in data/datasets/ "
                     "(or pass --data-dir <folder containing datasets/>)")


def load_gold(data_dir: Path) -> dict[str, str]:
    from claimsqa.data.datasets import load_dataset
    gold = {}
    for name in DATASETS:
        gold.update({q: g.answer_text for q, g in load_dataset(name, data_dir).gold.items()})
    return gold


def label_of(r: dict) -> str:
    """Method label as in the reports: arm, plus the variant / QA model where one varies."""
    if r["run_id"].startswith("exp2"):
        return f"{r['arm']}[qa={r['qa_model']}]"
    return f"{r['arm']}[{r['variant']}]" if r["variant"] else r["arm"]


def experiment_of(r: dict) -> str:
    return r["run_id"].rsplit("-", 1)[0]


def item_key(r: dict) -> str:
    """Rows with the same question, options and answer text share one labeling item."""
    opts = options_of(r["prompt"])
    raw = json.dumps([r["qid"], sorted(opts.items()), r["raw_output"]], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def classify(rows: list[dict]) -> None:
    for r in rows:
        r["_options"] = options_of(r["prompt"])
        r["_letter"], r["_rule"] = stated_letter(r["raw_output"], r["_options"])
        r["_item"] = None if r["_letter"] else item_key(r)


# ---------------------------------------------------------------- export

INSTRUCTIONS = """You are labeling answers written by a language model to multiple-choice medical questions.
Most of these answers do not name a single option letter. For each item, decide which option
the ANSWER itself commits to, judging only from what the answer says.

Rules:
- Do NOT use your own knowledge to decide which option is correct. Label what the answer implies,
  even if it is wrong.
- Give an option letter only if the answer clearly commits to exactly one option, by naming it,
  restating it, or by an unambiguous conclusion that matches it.
- Yes/no/maybe questions: "yes" if the answer concludes that the thing asked about is true / works /
  is associated; "no" if it concludes it is not; "maybe" only if it explicitly concludes that the
  evidence is unclear, mixed or inconclusive.
- NONE if the answer does not take a position: it only summarizes the context or the articles,
  wanders off topic, repeats itself, supports several options, or contradicts itself.

Additional rules (follow them exactly):
- Article or context summaries: give a letter only if the summary states the fact the question
  asks for (a paraphrase of an option counts, e.g. "46 chromosomes" = "23 pairs"). Otherwise NONE.
- Yes/no/maybe: "cannot be determined from the study" or "not clear, more research needed" as the
  answer's conclusion counts as maybe (C). A clear yes or no conclusion followed by a routine
  "more research is needed" stays yes or no. If the answer only says the article does not cover
  the question, it is NONE.
- "Depends on the patient": NONE, unless the answer also says the evidence is unclear, which
  makes it C.
- Near-matches: a diagnosis or drug that is not actually listed is NONE. For example,
  doxycycline is not counted as the option "tetracycline". If the answer names a listed option
  together with unlisted ones (e.g. "such as ciprofloxacin or doxycycline"), the listed one counts.
- Letter and text disagree: if the text restates another option in full, follow the text (e.g.
  "A. pH = 7.5, Pco2 = 34 ..." where those are option C's values -> C). Otherwise keep the letter
  the answer gives as its final answer (e.g. a calculation ending "Answer: D. 500 J" -> D).

Output: exactly one line per item, in a single code block, nothing else:
<item id>,<option letter or NONE>
Label every item below ({n} items, {first} to {last}). Example: i0001,B"""


def cmd_export(args) -> None:
    rows = load_rows()
    classify(rows)
    items: dict[str, dict] = {}
    for r in rows:
        if r["_item"] and r["_item"] not in items:
            items[r["_item"]] = {"key": r["_item"], "qid": r["qid"], "options": r["_options"],
                                 "question": _question_of(r["prompt"]), "answer": r["raw_output"].strip()}
    # stable order: by question, then answer text; ids i0001...
    ordered = sorted(items.values(), key=lambda it: (it["qid"], it["answer"]))
    for i, it in enumerate(ordered, 1):
        it["id"] = f"i{i:04d}"
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABEL_DIR / "items.jsonl", "w", encoding="utf-8") as f:   # id <-> key map + content
        for it in ordered:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    batches = LABEL_DIR / "batches"
    batches.mkdir(exist_ok=True)
    for old in batches.glob("batch_*.txt"):
        old.unlink()
    n_batches = 0
    for start in range(0, len(ordered), args.batch_size):
        chunk = ordered[start:start + args.batch_size]
        n_batches += 1
        parts = [INSTRUCTIONS.format(n=len(chunk), first=chunk[0]["id"], last=chunk[-1]["id"]), ""]
        for it in chunk:
            opts = "\n".join(f"  {k}. {v}" for k, v in sorted(it["options"].items()))
            parts.append(f"=== {it['id']} ===\nQUESTION: {it['question']}\nOPTIONS:\n{opts}\n"
                         f"ANSWER: {it['answer']}\n")
        (batches / f"batch_{n_batches:02d}.txt").write_text("\n".join(parts), encoding="utf-8")
    c = Counter("letter" if r["_letter"] else "needs label" for r in rows)
    print(f"answers: {len(rows)} | name an option letter: {c['letter']} | need a label: "
          f"{c['needs label']} ({len(ordered)} distinct answers)")
    print(f"wrote {n_batches} batches of up to {args.batch_size} items to {batches}")
    print(f"save each judge's replies as {LABEL_DIR}/labels_<judge>/<anything>.txt, then run `score`")


def _question_of(prompt: str) -> str:
    m = re.search(r"Question:\s*(.*?)\nAnswer Options:", prompt, re.S)
    return m.group(1).strip() if m else ""


# ---------------------------------------------------------------- score

_LABEL_LINE = re.compile(r"\b(i\d{4})\s*[,:;\t ]\s*\(?([A-Ja-j]|NONE|none|None)\)?\b")


def read_labels(items: dict[str, dict]) -> dict[str, dict[str, str]]:
    """{judge: {item id: letter or NONE}} from results/labeling/labels_<judge>/*."""
    judges = {}
    for d in sorted(LABEL_DIR.glob("labels_*")):
        if not d.is_dir():
            continue
        judge = d.name.removeprefix("labels_")
        labels: dict[str, str] = {}
        problems = Counter()
        for f in sorted(d.iterdir()):
            if not f.is_file():
                continue
            for m in _LABEL_LINE.finditer(f.read_text(encoding="utf-8", errors="replace")):
                iid, lab = m.group(1), m.group(2).upper()
                if iid not in items:
                    problems["unknown id"] += 1
                    continue
                if lab != "NONE" and lab not in items[iid]["options"]:
                    problems["letter not an option"] += 1
                    continue
                if iid in labels and labels[iid] != lab:
                    problems["conflicting duplicate"] += 1
                labels[iid] = lab
        missing = len(items) - len(labels)
        print(f"judge {judge}: {len(labels)}/{len(items)} items labeled"
              + (f", {missing} missing" if missing else "")
              + (f", skipped {dict(problems)}" if problems else ""))
        judges[judge] = labels
    return judges


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_score(args) -> None:
    rows = load_rows()
    classify(rows)
    gold = load_gold(find_data_dir(args.data_dir))
    items_path = LABEL_DIR / "items.jsonl"
    if not items_path.is_file():
        raise SystemExit("run `export` first")
    by_id = {}
    key_to_id = {}
    with open(items_path, encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            by_id[it["id"]] = it
            key_to_id[it["key"]] = it["id"]
    stale = {r["_item"] for r in rows if r["_item"]} - set(key_to_id)
    if stale:
        raise SystemExit(f"{len(stale)} answers have no labeling item: results changed, run `export` again")
    judges = read_labels(by_id)
    names = sorted(judges)

    # agreement between judges
    if len(names) >= 2:
        a, b = names[:2]
        both = [i for i in by_id if i in judges[a] and i in judges[b]]
        la, lb = [judges[a][i] for i in both], [judges[b][i] for i in both]
        agree = sum(x == y for x, y in zip(la, lb))
        print(f"agreement {a} vs {b}: {agree}/{len(both)} items ({100 * agree / max(1, len(both)):.1f}%), "
              f"Cohen's kappa {kappa(la, lb):.3f}")

    def consensus(iid: str) -> str | None:
        labs = [judges[j].get(iid) for j in names]
        if not names or any(x is None for x in labs) or len(set(labs)) != 1:
            return None
        return labs[0]

    def correct_with(r: dict, letter: str | None) -> bool:
        return bool(letter) and letter != "NONE" and r["_options"].get(letter) == gold[r["qid"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for r in rows:
        if r["_letter"]:
            cat, implied, ok = "letter", None, correct_with(r, r["_letter"])
            per_judge = {j: ok for j in names}
        else:
            iid = key_to_id[r["_item"]]
            c = consensus(iid)
            cat = "disputed" if c is None else ("none" if c == "NONE" else "implied")
            implied = c if cat == "implied" else None
            ok = correct_with(r, implied)
            per_judge = {j: correct_with(r, judges[j].get(iid)) for j in names}
        out_rows.append({"experiment": experiment_of(r), "label": label_of(r), "dataset": r["dataset"],
                         "qid": r["qid"], "category": cat, "stated_letter": r["_letter"],
                         "letter_rule": r["_rule"], "item_id": None if r["_letter"] else key_to_id[r["_item"]],
                         "judges": {j: judges[j].get(key_to_id[r["_item"]]) for j in names} if not r["_letter"] else {},
                         "implied": implied, "extracted": r["parsed_option"],
                         "gold": gold[r["qid"]], "correct_forced": bool(r["correct"]),
                         "correct_rescored": ok, **{f"correct_{j}": v for j, v in per_judge.items()}})
    with open(OUT_DIR / "rows.jsonl", "w", encoding="utf-8") as f:
        for o in out_rows:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    # accuracy table
    groups = defaultdict(list)
    for o in out_rows:
        groups[(o["experiment"], o["label"], o["dataset"])].append(o)
    fields = (["experiment", "label", "dataset", "n", "letter", "implied", "none", "disputed",
               "acc_forced", "acc_rescored"] + [f"acc_{j}" for j in names] + ["acc_letter_only"])
    table = []
    for (exp, lab, ds), g in sorted(groups.items()):
        cats = Counter(o["category"] for o in g)
        letter_rows = [o for o in g if o["category"] == "letter"]
        row = {"experiment": exp, "label": lab, "dataset": ds, "n": len(g),
               **{k: cats[k] for k in ("letter", "implied", "none", "disputed")},
               "acc_forced": _mean(o["correct_forced"] for o in g),
               "acc_rescored": _mean(o["correct_rescored"] for o in g),
               **{f"acc_{j}": _mean(o[f"correct_{j}"] for o in g) for j in names},
               "acc_letter_only": _mean(o["correct_rescored"] for o in letter_rows)}
        table.append(row)
    with open(OUT_DIR / "rescored_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)

    # constant-letter baselines from the answer key: always answering A, B, ... on each dataset's
    # sampled questions (letters as the model saw them)
    gold_letter = {}
    for r in rows:
        if r["qid"] not in gold_letter:
            gold_letter[r["qid"]] = next((k for k, v in r["_options"].items() if v == gold[r["qid"]]), None)
    base = []
    for ds in DATASETS:
        qs = sorted({o["qid"] for o in out_rows if o["dataset"] == ds})
        if not qs:
            continue
        cnt = Counter(gold_letter[q] for q in qs)
        top, k = cnt.most_common(1)[0]
        dist = " ".join(f"{x}:{cnt[x] / len(qs):.3f}" for x in sorted(c for c in cnt if c))
        base.append({"dataset": ds, "questions": len(qs), "best_constant_letter": top,
                     "best_constant_baseline": round(k / len(qs), 3), "share_of_correct_letters": dist})
    with open(OUT_DIR / "baselines.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(base[0]))
        w.writeheader()
        w.writerows(base)

    # extraction cross-check on letter answers
    mism = [o for o in out_rows if o["category"] == "letter" and o["extracted"] != o["stated_letter"]]
    _write_summary(table, base, names, mism, judges)
    print(f"wrote {OUT_DIR / 'rescored_accuracy.csv'}, baselines.csv, rows.jsonl, summary.md")


def _mean(it) -> float:
    v = list(it)
    return round(sum(v) / len(v), 4) if v else float("nan")


def _write_summary(table, base, names, mism, judges) -> None:
    md = ["# Rescored accuracy\n",
          "- **acc_forced**: the original score (the extraction step forced a letter for every answer).",
          "- **acc_rescored**: answers naming one option letter scored with that letter; answers "
          "without one scored by the option both judges say they imply; no option or disagreement = wrong.",
          f"- Judges: {', '.join(names) if names else 'none yet (all unlabeled answers count as wrong)'}; "
          "acc_<judge> uses that judge's labels alone.",
          "- **acc_letter_only**: accuracy on the answers that named a letter (a selected subset).",
          f"- Letter answers where the extraction read another letter: {len(mism)} "
          "(rescored with the stated letter; listed below).", ""]
    cols = list(table[0])
    md.append("| " + " | ".join(cols) + " |")
    md.append("|" + "---|" * len(cols))
    for r in table:
        md.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
    md += ["", "## Constant-letter baselines (answer key, sampled questions)", ""]
    md.append("| dataset | questions | best constant letter | its accuracy | share of correct letters |")
    md.append("|---|---|---|---|---|")
    for b in base:
        md.append(f"| {b['dataset']} | {b['questions']} | {b['best_constant_letter']} | "
                  f"{b['best_constant_baseline']:.3f} | {b['share_of_correct_letters']} |")
    if mism:
        md += ["", "## Letter answers where the extraction disagrees", ""]
        for o in mism[:30]:
            md.append(f"- {o['experiment']} {o['label']} {o['qid']}: stated {o['stated_letter']}, "
                      f"extracted {o['extracted']}")
    (OUT_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write blinded labeling batches")
    e.add_argument("--batch-size", type=int, default=75)
    e.set_defaults(func=cmd_export)
    s = sub.add_parser("score", help="rescore with the judges' labels")
    s.add_argument("--data-dir", default=None, help="folder that contains datasets/benchmark.json")
    s.set_defaults(func=cmd_score)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
