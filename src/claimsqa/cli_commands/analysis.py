"""`trace`, `diff` - from saved records only (no model loads)."""

from __future__ import annotations

import argparse
from pathlib import Path


def register(sub: argparse._SubParsersAction) -> None:
    t = sub.add_parser("trace", help="per-question trace as Markdown")
    t.add_argument("--run-id", required=True)
    t.add_argument("--qid", required=True)
    t.add_argument("--ordering", type=int, default=None)
    t.add_argument("--arm", default=None)
    t.add_argument("--out", default=None, help="write to file instead of stdout")
    t.set_defaults(func=cmd_trace)

    d = sub.add_parser("diff", help="questions where exactly one of two arms is correct")
    d.add_argument("--run-id", required=True)
    d.add_argument("--arms", required=True, help="A,B")
    d.add_argument("--dataset", default=None)
    d.add_argument("--out", default=None, help="CSV path")
    d.set_defaults(func=cmd_diff)


def cmd_trace(args) -> int:
    from claimsqa.eval.trace import trace

    md = trace(Path(args.output_dir) / args.run_id, args.qid, args.ordering, args.arm)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(md)
    return 0


def cmd_diff(args) -> int:
    from claimsqa.eval.diff import disagreements, write_csv

    a, b = [x.strip() for x in args.arms.split(",")]
    rows = disagreements(Path(args.output_dir) / args.run_id, a, b, args.dataset)
    if args.out:
        write_csv(rows, args.out)
        print(f"wrote {len(rows)} rows to {args.out}")
    else:
        for r in rows:
            print(f"{r['qid']}\tord{r['ordering']}\t{r['variant']}\t{r['correct_arm']} correct")
        print(f"{len(rows)} disagreements")
    return 0
