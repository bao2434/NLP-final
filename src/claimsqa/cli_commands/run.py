"""`run`, `status`, `report` (contracts/cli.md)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from claimsqa.config.loader import ConfigError, load_config, validate_methods
from claimsqa.data.subsets import FULL, read_subset, sort_qids
from claimsqa.runner.budget import Budget, default_budget
from claimsqa.runner.executor_defaults import DEFAULT_PARALLEL_GPU

log = logging.getLogger(__name__)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("run", help="run an experiment config or a team work plan")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="experiment YAML")
    src.add_argument("--plan", help="team work plan JSON")
    p.add_argument("--base", default=None, help="base config (default: configs/base.yaml)")
    p.add_argument("--set", action="append", default=[], dest="overrides",
                   help="override, e.g. --set retrieval.per_source_k=5")
    p.add_argument("--run-id", default=None)
    p.add_argument("--member", default=None)
    p.add_argument("--subset", default=None, help="question-ID list file (overrides config)")
    p.add_argument("--arms", default=None, help="comma-separated arm names to run")
    p.add_argument("--phase", choices=["context", "answer", "all"], default="all")
    p.add_argument("--time-budget", type=float, default=None, help="minutes (Kaggle: 675)")
    p.add_argument("--max-units", type=int, default=None)
    p.add_argument("--parallel", type=int, default=None,
                   help="questions processed at once, their LLM calls batched together "
                        f"(default: {DEFAULT_PARALLEL_GPU} with vLLM, else 1)")
    p.add_argument("--resume-from", default=None, help="previous output dir to import")
    p.add_argument("--pubmed-store", action="append", default=[],
                   help="extra read-only PubMed store(s)")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="validate and print the work, no models")
    p.set_defaults(func=cmd_run)

    s = sub.add_parser("status", help="progress of a run or a plan")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id")
    g.add_argument("--plan")
    s.set_defaults(func=cmd_status)

    r = sub.add_parser("report", help="score and report a finished (or --partial) run")
    r.add_argument("--run-id", required=True)
    r.add_argument("--run-dir", default=None, help="explicit run directory (e.g. merged/)")
    r.add_argument("--partial", action="store_true")
    r.set_defaults(func=cmd_report)


def _budget(args) -> Budget:
    minutes = args.time_budget if args.time_budget is not None else default_budget()
    return Budget(minutes, args.max_units)


def _opts(args, **kw):
    from claimsqa.runner.executor import RunOptions
    return RunOptions(output_dir=Path(args.output_dir), data_dir=Path(args.data_dir),
                      cache_path=Path(args.cache), phase=args.phase,
                      arms=[a for a in (args.arms or "").split(",") if a] or None,
                      budget=_budget(args), member=args.member, retry_failed=args.retry_failed,
                      fake_rules=args.fake_rules, pubmed_inputs=list(args.pubmed_store),
                      parallel=args.parallel, **kw)


def cmd_run(args) -> int:
    from claimsqa.runner.executor import RunItem, Runner
    from claimsqa.runner.resume import import_previous

    if args.resume_from:
        import_previous(args.resume_from, args.output_dir)
    if args.plan:
        return _run_plan(args)
    cfg, h = load_config(args.config, args.overrides, base_path=args.base)
    validate_methods(cfg)
    qlist = args.subset or cfg.question_list
    items = []
    from claimsqa.runner.workplan import ordered_qids
    if qlist == FULL:
        for ds in cfg.datasets:
            items.append(RunItem(ds, ordered_qids(ds, args.data_dir, cfg.sample)))
    else:
        path = Path(qlist)
        if not path.exists():
            alt = Path(args.config).parent
            for base in [alt, *alt.parents]:
                if (base / qlist).exists():
                    path = base / qlist
                    break
        ids = sort_qids(read_subset(path))
        for ds in cfg.datasets:
            sel = [q for q in ids if q.split(":", 1)[0] == ds]
            if sel:
                items.append(RunItem(ds, sel))
        if not items:
            raise ConfigError(f"subset {qlist} has no questions for datasets {cfg.datasets}")
    from claimsqa.runner.manifest import default_run_id
    run_id = args.run_id or default_run_id(cfg)
    runner = Runner(cfg, h, run_id, items, _opts(args, question_list=str(qlist)))
    if args.dry_run:
        print(f"run {run_id}: {len(runner.units)} units x {len(runner.arms)} arms; "
              f"{sum(len(i.qids) for i in items)} questions; variants "
              f"{[v.id for v in runner.variants]}")
        return 0
    code = runner.run()
    log.info("run %s finished with exit code %d", run_id, code)
    return code


def _run_plan(args) -> int:
    from claimsqa.runner.executor import RunItem, Runner
    from claimsqa.runner.workplan import load_plan, resolve

    plan_path = Path(args.plan)
    plan = load_plan(plan_path)
    if args.member and args.member != plan.member:
        raise ConfigError(f"--member {args.member} does not match plan member {plan.member}")
    args.member = plan.member
    resolved = resolve(plan, args.data_dir, plan_path, args.overrides)
    for r in resolved:
        validate_methods(r.config)
    # what this member runs, in order: the first thing to check in the log
    log.info("plan %s for %s: %d items (estimate %s GPU hours)", plan.plan_id, plan.member,
             len(resolved), plan.estimate.get("gpu_hours", "?"))
    for r in resolved:
        sel = r.item.selector()
        where = (f"positions [{sel['range'][0]},{sel['range'][1]})" if "range" in sel
                 else f"{len(r.qids)} listed questions")
        mode = ("one question at a time, strict latency" if r.config.strict_latency
                else "parallel")
        log.info("  %d. %s %s %s: %d questions, methods %s (%s) -> run %s", r.index + 1,
                 Path(r.item.experiment).stem, r.item.dataset, where, len(r.qids),
                 ", ".join(a.name for a in r.config.arms), mode, r.run_id)
    # group items by run id (same experiment = same run); keep plan order
    groups: dict[str, list] = {}
    for r in resolved:
        groups.setdefault(r.run_id, []).append(r)
    if args.dry_run:
        for rid, rs in groups.items():
            print(f"{rid}: " + "; ".join(f"{r.item.dataset} {len(r.qids)} q" for r in rs))
        return 0
    budget = _budget(args)
    worst = 0
    for rid, rs in groups.items():
        cfg = rs[0].config.model_copy(update={"datasets": [r.item.dataset for r in rs]})
        items = [RunItem(r.item.dataset, r.qids, shard=r.shard) for r in rs]
        opts = _opts(args, plan_id=plan.plan_id, question_list=f"plan:{plan.plan_id}")
        opts.budget = budget
        code = Runner(cfg, rs[0].config_hash, rid, items, opts).run()
        worst = max(worst, code)
        if code != 0:
            break
    return worst


def cmd_status(args) -> int:
    from claimsqa.records.store import RecordStore
    from claimsqa.runner.workplan import load_plan, resolve

    out = Path(args.output_dir)
    if args.run_id:
        rd = out / args.run_id
        if not (rd / "manifest.json").exists():
            print(f"no run {args.run_id} in {out}")
            return 1
        from claimsqa.eval.report import expected_count
        from claimsqa.records.schemas import RunManifest
        m = RunManifest.model_validate_json((rd / "manifest.json").read_text(encoding="utf-8"))
        recs = list(RecordStore(rd).iter_records())
        exp = expected_count(m)
        by: dict[str, int] = {}
        for r in recs:
            by[r.status] = by.get(r.status, 0) + 1
        print(f"{args.run_id}: {len(recs)}/{exp} records ({100 * len(recs) / max(exp, 1):.1f}%); "
              f"{by}; sessions {len(m.sessions)}")
        return 0
    plan = load_plan(args.plan)
    resolved = resolve(plan, args.data_dir, Path(args.plan))
    for r in resolved:
        rd = out / r.run_id
        keys = {(x.qid, x.ordering_index) for x in RecordStore(rd).iter_records()} \
            if rd.exists() else set()
        done = sum(1 for q in r.qids for o in range(r.config.orderings) if (q, o) in keys)
        total = len(r.qids) * r.config.orderings
        print(f"item {r.index}: {r.item.experiment} {r.item.dataset} {r.item.selector()} -> "
              f"{done}/{total} units started")
    return 0


def cmd_report(args) -> int:
    from claimsqa.eval.report import build_report

    rd = Path(args.run_dir) if args.run_dir else Path(args.output_dir) / args.run_id
    import json
    warnings = []
    mp = rd / "manifest.json"
    if mp.exists():
        warnings = json.loads(mp.read_text(encoding="utf-8")).get("merge_warnings", [])
    rep = build_report(rd, args.data_dir, partial=args.partial, warnings=warnings)
    print(f"report written to {rd / 'report'} ({rep['coverage']})")
    return 0
