"""`plan-split`, `merge` (contracts/cli.md, work-plan.md)."""

from __future__ import annotations

import argparse
from pathlib import Path


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("plan-split", help="write balanced team work plans")
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--plan-id", default="team4-v4")
    p.add_argument("--balanced", action="store_true",
                   help="cost-balanced split instead of the decided 4-member layout")
    p.add_argument("--orderings", type=int, choices=[1, 5], default=1)
    p.add_argument("--weights", default=None, help="weights JSON or a smoke report.json")
    p.add_argument("--experiments", default="exp1,exp2,exp3,exp4")
    p.add_argument("--out", default="plans")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_split)

    m = sub.add_parser("merge", help="merge members' outputs into one run per experiment")
    m.add_argument("--plans", nargs="+", required=True)
    m.add_argument("--inputs", nargs="+", required=True, help="members' output dirs, same order")
    m.add_argument("--out", required=True)
    m.add_argument("--partial", action="store_true")
    m.set_defaults(func=cmd_merge)


def cmd_split(args) -> int:
    from claimsqa.runner.plan_split import (
        cost_table,
        load_weights,
        split,
        team_plans,
        write_plans,
    )

    if args.members == 4 and not args.balanced and not args.weights:
        plans = team_plans(args.plan_id, args.orderings)   # checked: exact partition
    else:
        plans = split(args.members, args.plan_id, args.orderings, load_weights(args.weights),
                      tuple(e.strip() for e in args.experiments.split(",") if e.strip()))
    print(cost_table(plans))
    if not args.dry_run:
        for p in write_plans(plans, args.out):
            print(f"wrote {p}")
    return 0


def cmd_merge(args) -> int:
    from claimsqa.eval.merge import merge

    dirs, warnings = merge(args.plans, args.inputs, Path(args.out), args.data_dir, args.partial)
    for w in warnings:
        print(f"WARNING: {w}")
    for d in dirs:
        print(f"merged run: {d}")
    return 0
