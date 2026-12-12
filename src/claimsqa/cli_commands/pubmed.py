"""`prefetch-pubmed`, `probe-pubmed` (research R6): fetch PubMed once (internet session) and
reuse the stored results in GPU sessions with internet off."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("prefetch-pubmed", help="prepare queries and store PubMed results")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config")
    src.add_argument("--plan")
    p.add_argument("--subset", default=None)
    p.add_argument("--set", action="append", default=[], dest="overrides")
    p.add_argument("--store", default=None, help="default {output_dir}/pubmed_store.jsonl")
    p.add_argument("--max-units", type=int, default=None)
    p.add_argument("--batch", type=int, default=32, help="questions per batched query preparation")
    p.add_argument("--time-budget", type=float, default=None,
                   help="minutes; default 675 on Kaggle (stops before the 12-hour limit, exit 3)")
    p.set_defaults(func=cmd_prefetch)

    q = sub.add_parser("probe-pubmed", help="check the GLKB/NCBI endpoints (exit 4 on failure)")
    q.add_argument("--config", default=None)
    q.set_defaults(func=cmd_probe)


def _units(args):
    from claimsqa.config.loader import load_config
    from claimsqa.data.subsets import FULL, read_subset
    from claimsqa.runner.workplan import load_plan, ordered_qids, resolve

    if args.plan:
        plan = load_plan(args.plan)
        resolved = resolve(plan, args.data_dir, Path(args.plan), args.overrides)
        cfg = resolved[0].config
        qids = []
        for r in resolved:
            qids += [q for q in r.qids if q not in qids]
        return cfg, qids
    cfg, _ = load_config(args.config, args.overrides)
    ql = args.subset or cfg.question_list
    if ql == FULL:
        qids = [q for ds in cfg.datasets for q in ordered_qids(ds, args.data_dir, cfg.sample)]
    else:
        qids = [q for q in read_subset(ql) if q.split(":", 1)[0] in cfg.datasets]
    return cfg, qids


def cmd_prefetch(args) -> int:
    from claimsqa.data.datasets import load_dataset
    from claimsqa.data.orderings import apply, make_orderings
    from claimsqa.models.registry import ModelHub
    from claimsqa.prompts import Prompts
    from claimsqa.retrieval.pubmed_client import PubMedClient
    from claimsqa.retrieval.pubmed_store import PubMedStore
    from claimsqa.retrieval.query_prep import generate_prepared_batch
    from claimsqa.runner.cache import Cache

    cfg, qids = _units(args)
    store = PubMedStore(args.store or Path(args.output_dir) / "pubmed_store.jsonl")
    cache = Cache(args.cache)
    hub = ModelHub(cfg, cache, args.fake_rules)
    prompts = Prompts(cfg.prompts_version)
    from claimsqa.corpora.chunking import Chunker
    client = PubMedClient(cfg.pubmed, chunker=Chunker(
        cfg.chunking, embed=lambda t: hub.embedder().embed(t)))
    datasets = {}
    from claimsqa.runner.budget import default_budget
    minutes = args.time_budget if args.time_budget is not None else default_budget()
    started = time.monotonic()
    units = [(o, qid) for o in range(cfg.orderings) for qid in qids]  # ordering rounds
    if args.max_units is not None:
        units = units[:args.max_units]

    def out_of_time() -> bool:
        return minutes is not None and (time.monotonic() - started) / 60 >= minutes

    n = ok = failed = 0
    stopped = False
    log.info("prefetch: %d units (%d questions x %d orderings), batches of %d", len(units),
             len(qids), cfg.orderings, args.batch)
    for start in range(0, len(units), max(1, args.batch)):
        if out_of_time():
            stopped = True
            break
        batch = []
        for o, qid in units[start:start + args.batch]:
            ds = qid.split(":", 1)[0]
            if ds not in datasets:
                datasets[ds] = load_dataset(ds, args.data_dir)
            q = datasets[ds].by_qid[qid]
            batch.append((o, qid, q.text, apply(q, make_orderings(q, cfg.orderings, cfg.seed)[o])))
        # query preparation: everything not yet in the store, in one batched LLM call per prompt
        todo = [b for b in batch if store.get_prepared(b[1], b[0]) is None]
        if todo:
            made = generate_prepared_batch([(t, opts) for _, _, t, opts in todo],
                                           hub.llm(cfg.models.pipeline_llm), prompts,
                                           cfg.generation.max_new_tokens, cfg.seed)
            for (o, qid, _, _), pq in zip(todo, made):
                store.put_prepared(qid, o, pq)
        for o, qid, _, _ in batch:
            if out_of_time():
                stopped = True
                break
            pq = store.get_prepared(qid, o)
            n += 1
            prev = store.get_pubmed(qid, o)
            if (prev and prev.get("status") == "ok" and prev.get("query_hash") == pq.query_hash
                    and prev.get("chunking") == client.chunker.fingerprint_hash()
                    and len(prev.get("docs", [])) >= min(cfg.pubmed.articles, 1)):
                ok += 1
                continue
            try:
                result = client.fetch(pq.query_text, cfg.pubmed.articles)
            except Exception as e:
                log.warning("%s/%d: %s", qid, o, e)
                result = {"status": "failed", "docs": [], "error": str(e)}
            store.put_pubmed(qid, o, pq.query_hash, result)
            ok += result.get("status") == "ok"
            failed += result.get("status") != "ok"
        elapsed = time.monotonic() - started
        if n:
            eta = elapsed / n * (len(units) - n)
            log.info("prefetch %d/%d (%.1f%%) | ok %d, failed %d | %.0f min elapsed, ETA %.0f min",
                     n, len(units), 100 * n / len(units), ok, failed, elapsed / 60, eta / 60)
        if stopped:
            break
    print(f"prefetched {n} units: {ok} ok, {failed} failed; store {store.path}")
    if stopped:
        print(f"time budget of {minutes} min reached; run again in a new session to continue")
        return 3
    return 0


def cmd_probe(args) -> int:
    from claimsqa.config.schema import PubMedConfig
    from claimsqa.retrieval.pubmed_client import PubMedClient

    cfg = PubMedConfig()
    if args.config:
        from claimsqa.config.loader import load_config
        cfg = load_config(args.config)[0].pubmed
    client = PubMedClient(cfg)
    print(f"GLKB API key: {'set' if client.has_key() else 'NOT set'} "
          f"(env {cfg.api_key_env}; sent as "
          f"{'query parameter ' + cfg.api_key_param if cfg.api_key_param else 'header ' + str(cfg.api_key_header)})")
    try:
        res = client.probe()
    except Exception as e:
        print(f"probe failed: {type(e).__name__}: {e}")
        return 4
    for k, v in res.items():
        print(f"{k}: {v}")
    return 0 if all(v == "ok" for v in res.values()) else 4
