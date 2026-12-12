"""Two-phase executor (research R9).

Context phase per unit: query prep -> retrieval (shared by every arm) -> each arm's
`build_context` (pipeline LLM). Answer phase per QA model: final QA + answer extraction, one
PredictionRecord (fsync'd JSONL line) per (question, ordering, arm, QA model, variant).
QA models equal to the pipeline LLM are answered right after each unit's context phase; other
QA models (Exp 2) are answered afterwards over the saved contexts, one model in memory at a time.

With `parallel` > 1, that many units run at once in worker threads; their LLM calls are merged
into shared vLLM calls (models/batching.py). Each worker has its own Toolkit and timers, so every
unit is computed exactly as on its own.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claimsqa.config.schema import ArmConfig, ExperimentConfig
from claimsqa.config.variants import Variant, context_signature, expand
from claimsqa.corpora.chunking import Chunker
from claimsqa.data.datasets import LoadedDataset, load_dataset
from claimsqa.data.orderings import apply, make_orderings, map_back
from claimsqa.data.subsets import list_hash
from claimsqa.methods import get_method, load_plugins
from claimsqa.methods.base import Method, WorkUnitView
from claimsqa.methods.toolkit import Toolkit
from claimsqa.models.registry import ModelHub
from claimsqa.prompts import Prompts, all_hashes
from claimsqa.qa.answer import QAResult, answer_questions
from claimsqa.records.jsonl import JsonlLog
from claimsqa.records.schemas import MethodOutput, PredictionRecord, RetrievalResult, record_key
from claimsqa.records.store import ArtifactStore, RecordStore
from claimsqa.retrieval.pubmed_client import PubMedClient
from claimsqa.retrieval.pubmed_store import PubMedStore
from claimsqa.retrieval.query_prep import get_or_prepare
from claimsqa.retrieval.retrieve import Retriever
from claimsqa.runner import hardware
from claimsqa.runner.budget import Budget
from claimsqa.runner.cache import Cache, namespace
from claimsqa.runner.manifest import ManifestStore
from claimsqa.runner.progress import _dur
from claimsqa.runner.timing import Timer
from claimsqa.runner.units import WorkUnit, make_units

log = logging.getLogger(__name__)

EXIT_OK, EXIT_BUDGET = 0, 3


@dataclass
class RunItem:
    dataset: str
    qids: list[str]
    label: str = ""
    shard: dict | None = None


@dataclass
class RunOptions:
    output_dir: Path
    data_dir: Path
    cache_path: Path
    phase: str = "all"
    arms: list[str] | None = None
    budget: Budget = field(default_factory=Budget)
    member: str | None = None
    plan_id: str | None = None
    retry_failed: bool = False
    fake_rules: str | None = None
    pubmed_inputs: list[str] = field(default_factory=list)
    question_list: str = "full"
    parallel: int | None = None   # None: DEFAULT_PARALLEL_GPU with vLLM, else 1


class ContextStore:
    """Built contexts per (context signature, qid, ordering, arm) as `contexts.jsonl` in the run
    directory. The answer phase reads them, so other QA models (Exp 2) reuse the same context."""

    def __init__(self, path: Path | None):
        self.log = JsonlLog(path, lambda o: (o["sig"], o["qid"], int(o["ord"]), o["arm"]))

    def get(self, sig: str, qid: str, ord_: int, arm: str) -> dict | None:
        obj = self.log.get((sig, qid, int(ord_), arm))
        return {**obj["data"], "status": obj["status"]} if obj else None

    def put(self, sig: str, qid: str, ord_: int, arm: str, status: str, data: dict) -> None:
        self.log.append({"sig": sig, "qid": qid, "ord": int(ord_), "arm": arm, "status": status,
                         "data": data})

    def drop_failed(self) -> None:
        self.log.rewrite(lambda o: o["status"] == "done")


class Runner:
    def __init__(self, cfg: ExperimentConfig, cfg_hash: str, run_id: str, items: list[RunItem],
                 opts: RunOptions):
        self.cfg = cfg
        self.cfg_hash = cfg_hash
        self.run_id = run_id
        self.items = items
        self.opts = opts
        self.run_dir = opts.output_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        load_plugins(cfg.plugins)
        self.variants: list[Variant] = expand(cfg)
        self.arms: list[ArmConfig] = [a for a in cfg.arms
                                      if not opts.arms or a.name in opts.arms]
        self.method_cls: dict[str, type[Method]] = {a.name: get_method(a.method) for a in self.arms}
        self.datasets: dict[str, LoadedDataset] = {}
        for it in items:
            if it.dataset not in self.datasets:
                self.datasets[it.dataset] = load_dataset(it.dataset, opts.data_dir)
        for it in items:
            missing = [q for q in it.qids if q not in self.datasets[it.dataset].by_qid]
            if missing:
                raise ValueError(f"unknown question IDs for {it.dataset}: {missing[:5]}")
        self.units: list[WorkUnit] = make_units(
            [[(q, it.dataset) for q in it.qids] for it in items], cfg.orderings, cfg.schedule)
        self._orderings: dict[str, list] = {}
        self._tl = threading.local()      # per worker thread: Toolkit, step timings
        self._lock = threading.RLock()    # progress, scoring, manifest

    # ------------------------------------------------------------------ per-thread state
    @property
    def tools(self) -> Toolkit:
        t = getattr(self._tl, "tools", None)
        if t is None:
            t = self._tl.tools = Toolkit(self.cfg, self.hub, self.cache, self.prompts)
        return t

    @property
    def _unit_t(self) -> dict[str, float]:
        t = getattr(self._tl, "unit_t", None)
        if t is None:
            t = self._tl.unit_t = {}
        return t

    @_unit_t.setter
    def _unit_t(self, value: dict[str, float]) -> None:
        self._tl.unit_t = value

    # ------------------------------------------------------------------ helpers
    def expected_keys(self, unit: WorkUnit) -> list[tuple]:
        return [record_key(self.run_id, unit.qid, unit.ordering_index, a.name, qa, v.id)
                for v in self.variants for a in self.arms for qa in v.config.models.qa_models]

    def ordering(self, qid: str, idx: int):
        got = self._orderings.get(qid)
        if got is None:
            got = make_orderings(self._question(qid), self.cfg.orderings, self.cfg.seed)
            self._orderings[qid] = got
        return got[idx]

    def _question(self, qid: str):
        ds = qid.split(":", 1)[0]
        return self.datasets[ds].by_qid[qid]

    def needs_gpu(self) -> bool:
        used = {self.cfg.models.pipeline_llm, self.cfg.models.embedder, self.cfg.models.reranker}
        for v in self.variants:
            used |= set(v.config.models.qa_models)
        return any(self.cfg.model_registry[m].backend != "fake" for m in used)

    def qa_models(self) -> list[str]:
        seen: list[str] = []
        for v in self.variants:
            for m in v.config.models.qa_models:
                if m not in seen:
                    seen.append(m)
        return seen

    # ------------------------------------------------------------------ main loop
    def _open_cache(self) -> Cache:
        """The shared cache, or for a strict-latency run (Exp 4) a cache of its own.

        Strict runs must measure every stage from scratch, so their cache (`cache-<experiment>`
        next to the shared one) belongs to that run alone: a marker file names the run, and a
        non-empty cache without it (or of another run) is refused. Other runs read every
        `cache-*` folder read-only as a fallback, so work done by Exp 4 is reused later (Exp 1-3
        on the same questions) without ever flowing back into Exp 4."""
        shared = Path(self.opts.cache_path)
        if self.cfg.strict_latency:
            own = shared.parent / f"cache-{self.cfg.experiment}"
            marker = own / "OWNER.txt"
            if own.exists() and any(own.glob("*.jsonl")):
                owner = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
                if owner != self.run_id:
                    from claimsqa.config.loader import ConfigError
                    raise ConfigError(
                        f"{own} already holds cached work of {owner or 'an unknown run'}, not of "
                        f"{self.run_id}: a strict-latency run must start from an empty cache. "
                        "Remove that folder (or use a fresh output directory).")
            own.mkdir(parents=True, exist_ok=True)
            marker.write_text(self.run_id + "\n", encoding="utf-8")
            log.info("strict latency: own cache %s (one question at a time, models warmed up "
                     "first, waiting excluded)", own)
            return Cache(own)
        fallbacks = [Cache(d, readonly=True) for d in sorted(shared.parent.glob("cache-*"))
                     if d.is_dir() and d.resolve() != shared.resolve()]
        if fallbacks:
            log.info("reusing cached work (read-only) from %s",
                     ", ".join(f.path.name for f in fallbacks if f.path))
        return Cache(shared, fallbacks=fallbacks)

    def _preload(self) -> None:
        """Strict latency: load and warm up every model and index before the first question, so
        no stage time includes loading. Warm-up calls bypass the cache."""
        from claimsqa.corpora.levels import sources_for
        from claimsqa.models.generator import GenParams
        t0 = time.perf_counter()
        self.hub.tokenizer().count("warm up")
        for m in self.qa_models() + [self.cfg.models.pipeline_llm]:
            gen = self.hub.llm(m)
            gen.inner.generate(["Reply with OK."], GenParams(4, 0.0, self.cfg.seed))
        self.hub.embedder().inner.embed(["warm up"])
        self.hub.reranker().inner.score("warm up", ["warm up"])
        self.hub.ner().inner.entities("Insulin lowers blood glucose.")
        for v in self.variants:
            for src in sources_for(v.config.corpus_level):
                if src != "pubmed":
                    self.retriever.source(src)
        log.info("strict latency: models and indexes loaded and warmed up in %s",
                 _dur(time.perf_counter() - t0))

    def _isolated(self, v: Variant, arm: str):
        """Strict latency: each (setting, method) is measured from scratch, with cache keys of its
        own, so it never reuses part of another one's batched LLM work at an averaged share of
        that batch's time. Work shared through the per-question memo (claim extraction,
        relevance, triples, graphs) is the identical computation and is charged at its measured
        time. The first variant's work is also written under the plain keys, so later
        experiments reuse it (Exp 4 lists k = 10, Exp 1's k, first)."""
        if not self.cfg.strict_latency:
            return contextlib.nullcontext()
        first = bool(self.variants) and v.id == self.variants[0].id
        return namespace(f"strict:{v.id}:{arm}", mirror=first)

    def _time_query_prep(self, unit: WorkUnit, q, options: dict[str, str], stored) -> float:
        """Strict latency: the stored (prefetched) query costs nothing to load, so generate it
        again (rewrite + HyDE, two LLM calls) to measure the stage. Retrieval still uses the
        stored query, which the prefetched PubMed results belong to."""
        from claimsqa.retrieval.query_prep import generate_prepared
        timer = Timer()
        with timer("query_prep"):
            pq = generate_prepared(q.text, options, self.hub.llm(self.cfg.models.pipeline_llm),
                                   self.prompts, self.cfg.generation.max_new_tokens,
                                   self.cfg.seed)
        if stored is not None and pq.query_hash != stored.query_hash:
            log.info("%s: regenerated query differs from the stored one (timing only; the "
                     "stored query is used)", self._tag(unit))
        return timer.stages["query_prep"]

    # ------------------------------------------------------------------ log helpers
    def _tag(self, unit: WorkUnit, v: Variant | None = None, arm: str = "") -> str:
        """`exp1 P0 mmlu:0123/0 [k=5] [w2]` for the monitoring log."""
        parts = [self.cfg.experiment.split("_")[0]]
        if arm:
            parts.append(arm)
        parts.append(f"{unit.qid}/{unit.ordering_index}")
        if v is not None and len(self.variants) > 1:
            parts.append(f"[{v.id}]")
        name = threading.current_thread().name
        if name.startswith("unit-worker-"):
            parts.append(f"[w{name.rsplit('-', 1)[-1]}]")
        return " ".join(parts)

    def run(self) -> int:
        opts = self.opts
        info, devs = hardware.check(self.cfg.hardware.required_accelerator,
                                    self.cfg.hardware.allow_accelerator_mismatch,
                                    needs_gpu=self.needs_gpu())
        all_qids = [q for it in self.items for q in it.qids]
        manifest = ManifestStore(self.run_dir)
        file_hashes = {n: d.file_sha256 for n, d in self.datasets.items()}
        from claimsqa.corpora.indexes import read_manifest
        corpus = read_manifest(opts.data_dir / "corpora")
        manifest.open(self.run_id, self.cfg, self.cfg_hash,
                      question_list=opts.question_list, question_list_hash=list_hash(all_qids),
                      question_count=len(all_qids), dataset_files=file_hashes,
                      orderings={"count": self.cfg.orderings, "seed": self.cfg.seed},
                      prompt_hashes=all_hashes(self.cfg.prompts_version),
                      corpus_versions={k: {"content_hash": v.get("content_hash"),
                                           "n_chunks": v.get("n_chunks")}
                                       for k, v in corpus.items()},
                      index_hashes={k: {"bm25": v.get("bm25_backend"),
                                        "dense": v.get("dense_backend")}
                                    for k, v in corpus.items()},
                      hardware={**info.as_dict(),
                                "backend": self.cfg.model_registry[self.cfg.models.pipeline_llm].backend},
                      plan_id=opts.plan_id, member=opts.member,
                      shard=self._shard_info(all_qids))
        manifest.add_deviations(devs)
        session = manifest.start_session()

        self.cache = self._open_cache()
        self.records = RecordStore(self.run_dir)
        self.artifacts = ArtifactStore(self.run_dir)
        self.contexts = ContextStore(self.run_dir / "contexts.jsonl")
        self.hub = ModelHub(self.cfg, self.cache, opts.fake_rules)
        self.prompts = Prompts(self.cfg.prompts_version)
        self.store = PubMedStore(opts.output_dir / "pubmed_store.jsonl",
                                 opts.pubmed_inputs + [str(opts.data_dir / "pubmed_store.jsonl")])
        self.retriever = Retriever(
            self.cfg, opts.data_dir, self.store, self.cache,
            embed=lambda texts: self.hub.embedder().embed(texts),
            client_factory=lambda: PubMedClient(
                self.cfg.pubmed, chunker=Chunker(self.cfg.chunking,
                                                 embed=lambda t: self.hub.embedder().embed(t))))
        if opts.retry_failed:
            self._drop_failed()

        pipeline = self.cfg.models.pipeline_llm
        immediate = [m for m in self.qa_models() if m == pipeline]
        deferred = [m for m in self.qa_models() if m != pipeline]
        code = EXIT_OK
        done_units = 0
        from claimsqa.runner.progress import Progress
        already = sum(all(self.records.has(k) for k in self.expected_keys(u)) for u in self.units)
        self.progress = Progress(f"run {self.run_id}", len(self.units), already,
                                 opts.budget.minutes)
        for rec in self.records.iter_records():
            self._score(rec)
        try:
            todo_units = [u for u in self.units
                          if not all(self.records.has(k) for k in self.expected_keys(u))]
            if self.cfg.strict_latency and todo_units:
                self._preload()

            def one_unit(unit: WorkUnit) -> None:
                t_unit = time.perf_counter()
                self._unit_t = {}
                if opts.phase in ("context", "all"):
                    self.context_phase(unit)
                if opts.phase in ("answer", "all"):
                    t_qa = time.perf_counter()
                    for m in immediate:
                        self.answer_phase(unit, m)
                    self._unit_t["qa"] = time.perf_counter() - t_qa
                with self._lock:
                    opts.budget.tick()
                    self.progress.unit_done(f"{unit.qid}/{unit.ordering_index}",
                                            time.perf_counter() - t_unit, self._unit_detail())
                    manifest.update(models={**(manifest.data.models if manifest.data else {}),
                                            **self.hub.loaded})

            done_units, stopped = self._run_units(todo_units, one_unit, self._workers())
            if stopped:
                code = EXIT_BUDGET
            if code == EXIT_OK and opts.phase in ("answer", "all"):
                for m in deferred:
                    todo = sum(1 for u in self.units if self._pending_answers(u, m))
                    log.info("run %s: answering %d units with %s (contexts reused)",
                             self.run_id, todo, m)
                    finished = 0
                    for unit in self.units:
                        if opts.budget.exhausted():
                            code = EXIT_BUDGET
                            break
                        t_ans = time.perf_counter()
                        if self.answer_phase(unit, m):
                            opts.budget.tick()
                            finished += 1
                            log.info("%s [%s]: answered %s in %s", self._tag(unit), m,
                                     ", ".join(a.name for a in self.arms),
                                     _dur(time.perf_counter() - t_ans))
                            if finished % 25 == 0 or finished == todo:
                                log.info("run %s: %s answered %d/%d | %s", self.run_id, m,
                                         finished, todo, self.progress.accuracy())
                    if code != EXIT_OK:
                        break
                    self.hub.close_llm(m)
            if code == EXIT_OK and not self.is_complete():
                code = EXIT_BUDGET if opts.phase != "all" else EXIT_OK
        finally:
            manifest.update(models={**(manifest.data.models if manifest.data else {}),
                                    **self.hub.loaded})
            manifest.end_session(session, done_units, code)
        return code

    def _workers(self) -> int:
        if self.cfg.strict_latency:
            if self.opts.parallel not in (None, 1):
                log.warning("strict latency: --parallel %s ignored, one question at a time",
                            self.opts.parallel)
            return 1
        if self.opts.parallel is not None:
            return max(1, self.opts.parallel)
        from claimsqa.runner.executor_defaults import DEFAULT_PARALLEL_GPU
        backend = self.cfg.model_registry[self.cfg.models.pipeline_llm].backend
        return DEFAULT_PARALLEL_GPU if backend == "vllm" else 1

    def _run_units(self, units: list[WorkUnit], fn, workers: int) -> tuple[int, bool]:
        """Run `fn` over the units with `workers` threads (1 = in order, in this thread). A new
        unit starts only while the budget lasts; units already started are finished. Returns
        (units done, stopped by the budget)."""
        budget = self.opts.budget
        if workers <= 1 or len(units) <= 1:
            done = 0
            for unit in units:
                if budget.exhausted():
                    log.info("stopping: %s", budget.reason())
                    return done, True
                fn(unit)
                done += 1
            return done, False
        log.info("processing %d questions at a time; their LLM calls share vLLM batches",
                 workers)
        queue = list(reversed(units))
        state = {"done": 0, "stopped": False, "error": None, "active": workers}
        cv = threading.Condition()

        def take() -> WorkUnit | None:
            with cv:
                if state["error"] is not None or not queue:
                    return None
                if budget.exhausted():
                    if not state["stopped"]:
                        log.info("stopping: %s (finishing the questions already started)",
                                 budget.reason())
                    state["stopped"] = True
                    return None
                budget.begin()
                return queue.pop()

        def worker() -> None:
            try:
                while True:
                    unit = take()
                    if unit is None:
                        return
                    fn(unit)
                    with cv:
                        state["done"] += 1
            except BaseException as e:  # stop the others; re-raised in the main thread
                with cv:
                    state["error"] = state["error"] or e
            finally:
                with cv:
                    state["active"] -= 1
                    # fewer threads can call the LLM now: don't let batches wait for them
                    self.hub.set_workers(max(1, state["active"]))

        self.hub.set_workers(workers)
        threads = [threading.Thread(target=worker, name=f"unit-worker-{i}", daemon=True)
                   for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.hub.set_workers(1)
        if state["error"] is not None:
            raise state["error"]
        return state["done"], state["stopped"]

    def _unit_detail(self) -> str:
        """Wall-clock time of this unit per step, e.g. `time prep 4s retrieval 2s B1 3s P 4min
        qa 50s` (an arm also pays for the shared claim extraction when it runs first)."""
        from claimsqa.runner.progress import _dur
        parts = [f"{k} {_dur(v)}" for k, v in self._unit_t.items() if v >= 0.5]
        return ("time " + " ".join(parts)) if parts else ""

    def _shard_info(self, qids: list[str]) -> dict | None:
        shards = [it.shard for it in self.items if it.shard]
        if not shards:
            return None
        return {"items": shards, "qids": qids, "qid_list_hash": list_hash(qids)}

    def _drop_failed(self) -> None:
        self.contexts.drop_failed()
        kept = [r for r in self.records.iter_records() if r.status == "done"]
        tmp = self.records.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(r.model_dump_json() + "\n")
        tmp.replace(self.records.path)
        self.records = RecordStore(self.run_dir)

    def is_complete(self) -> bool:
        return all(self.records.has(k) for u in self.units for k in self.expected_keys(u))

    # ------------------------------------------------------------------ context phase
    def view(self, unit: WorkUnit, pq, retrieval: RetrievalResult | None) -> WorkUnitView:
        q = self._question(unit.qid)
        return WorkUnitView(qid=q.qid, dataset=q.dataset, topic=q.topic, question_text=q.text,
                            options=apply(q, self.ordering(unit.qid, unit.ordering_index)),
                            ordering_index=unit.ordering_index, prepared_query=pq,
                            retrieval=retrieval)

    @staticmethod
    def _variant_arm(v: Variant, a: ArmConfig) -> ArmConfig:
        """The arm as this variant configures it (Exp 4 sets k in the variant's arms)."""
        return next((x for x in v.config.arms if x.name == a.name), a)

    def context_phase(self, unit: WorkUnit) -> None:
        pending: list[tuple[Variant, ArmConfig, str]] = []
        for v in self.variants:
            for a in self.arms:
                va = self._variant_arm(v, a)
                sig = context_signature(v, va)
                if self.contexts.get(sig, unit.qid, unit.ordering_index, a.name) is None:
                    pending.append((v, va, sig))
        if not pending:
            return
        q = self._question(unit.qid)
        options = apply(q, self.ordering(unit.qid, unit.ordering_index))
        needs_retrieval = any(self.method_cls[a.name].needs_retrieval for _, a, _ in pending)
        pq = None
        prep_t: dict[str, float] = {}
        failure: str | None = None
        if needs_retrieval:
            t0 = time.perf_counter()
            from_store = False
            try:
                pq, from_store = get_or_prepare(
                    unit.qid, unit.ordering_index, q.text, options, self.store,
                    lambda: self.hub.llm(self.cfg.models.pipeline_llm), self.prompts,
                    self.cfg.generation.max_new_tokens, self.cfg.seed)
            except Exception as e:  # recorded per arm, run continues
                log.exception("query preparation failed for %s/%d", unit.qid, unit.ordering_index)
                failure = f"query preparation failed: {e}"
            prep_t["query_prep"] = time.perf_counter() - t0
            if self.cfg.strict_latency and from_store and failure is None:
                try:
                    prep_t["query_prep"] = self._time_query_prep(unit, q, options, pq)
                except Exception:  # timing only: never fail the question over it
                    log.exception("timing query preparation failed for %s/%d", unit.qid,
                                  unit.ordering_index)
            self._unit_t["prep"] = prep_t["query_prep"]

        levels: list[str] = []
        for v, _, _ in pending:
            if v.config.corpus_level not in levels:
                levels.append(v.config.corpus_level)
        retrievals: dict[str, RetrievalResult | None] = {}
        retr_t: dict[str, float] = {}
        for level in levels:
            if not needs_retrieval or pq is None:
                retrievals[level] = None
                continue
            t0 = time.perf_counter()
            try:
                retrievals[level] = self.retriever.retrieve(unit.qid, unit.ordering_index, pq, level)
            except Exception as e:
                log.exception("retrieval failed for %s/%d", unit.qid, unit.ordering_index)
                retrievals[level] = None
                failure = failure or f"retrieval failed: {e}"
            retr_t[level] = time.perf_counter() - t0
            self._unit_t["retrieval"] = self._unit_t.get("retrieval", 0.0) + retr_t[level]
        if needs_retrieval:
            log.info("%s: query prep %s, retrieval %s%s", self._tag(unit),
                     _dur(prep_t.get("query_prep", 0.0)),
                     " + ".join(f"{_dur(t)} ({lv})" if len(retr_t) > 1 else _dur(t)
                                for lv, t in retr_t.items()) or "-",
                     f" | {failure}" if failure else "")

        for level in levels:
            self.tools.begin_unit()  # shared extraction is per (unit, corpus level)
            retrieval = retrievals[level]
            failed_retrieval = retrieval is not None and retrieval.pubmed_status == "failed"
            view = self.view(unit, pq, retrieval)
            for v, a, sig in [p for p in pending if p[0].config.corpus_level == level]:
                if self.contexts.get(sig, unit.qid, unit.ordering_index, a.name) is not None:
                    continue  # same context already built for another variant (Exp 2)
                cls = self.method_cls[a.name]
                shared_t = ({**prep_t, "retrieval": retr_t.get(level, 0.0)}
                            if cls.needs_retrieval else {})
                base = {"retrieval_ref": retrieval.ref if retrieval else None,
                        "shared_latency": shared_t, "dataset": q.dataset, "topic": q.topic}
                if failed_retrieval and cls.needs_retrieval:
                    self.contexts.put(sig, unit.qid, unit.ordering_index, a.name,
                                      "failed_retrieval", {**base, "error": "PubMed retrieval failed"})
                    continue
                if failure and cls.needs_retrieval:
                    self.contexts.put(sig, unit.qid, unit.ordering_index, a.name, "error",
                                      {**base, "error": failure})
                    continue
                t_arm = time.perf_counter()
                with self._isolated(v, a.name):
                    self._build_arm(unit, v, a, sig, cls, view, base)
                self._unit_t[a.name] = self._unit_t.get(a.name, 0.0) + time.perf_counter() - t_arm

    def _build_arm(self, unit: WorkUnit, v: Variant, a: ArmConfig, sig: str, cls: type[Method],
                   view: WorkUnitView, base: dict) -> None:
        timer: Timer = self.tools.begin_arm()
        tag = self._tag(unit, v, a.name)
        is_claims = getattr(cls, "name", "") == "claims"
        if is_claims:  # P0 / P: a log line as each stage finishes
            timer.on_stage = lambda stage, secs: log.info(
                "%s: %s %s", tag, stage.replace("_", " "), _dur(max(0.0, secs)))
        t_arm = time.perf_counter()
        try:
            settings = cls.Settings.model_validate(a.settings)
            method = cls(settings, self.tools)
            with timer("context"):
                out: MethodOutput = method.build_context(view)
        except Exception as e:
            log.exception("arm %s failed on %s/%d", a.name, unit.qid, unit.ordering_index)
            self.contexts.put(sig, unit.qid, unit.ordering_index, a.name, "error",
                              {**base, "error": f"{type(e).__name__}: {e}"})
            return
        st = out.stats or {}
        wall = _dur(time.perf_counter() - t_arm)
        if "prompt5_calls" in st:  # CLAIMS methods: the workload behind their time
            log.info("%s: context built in %s | %s claims, %s roots, component %.0f claims on "
                     "average (max %s), %s summaries, %s compression calls, layers max %s", tag,
                     wall, st.get("n_claims"), st.get("n_roots"),
                     st.get("component_claims_mean") or 0, st.get("component_claims_max"),
                     st.get("prompt5_calls"), st.get("compression_calls"),
                     st.get("n_layers_max"))
        else:
            log.info("%s: context built in %s", tag, wall)
        timings = {k: v_ for k, v_ in timer.as_dict().items() if v_ > 0}
        out.stage_timings = {**out.stage_timings, **timings}
        out.cache_hits = sorted(set(out.cache_hits) | timer.cache_hits)
        budget = self.cfg.qa.max_context_tokens
        tok = self.hub.tokenizer()
        if out.context and tok.count(out.context) > budget:  # safety net (method rule 5)
            out.context = tok.truncate(out.context, budget)
            out.context_tokens = tok.count(out.context)
            if "truncated" not in out.flags:
                out.flags.append("truncated")
        ref = self.artifacts.put(a.name, unit.qid, unit.ordering_index,
                                 {"method_output": out.model_dump(mode="json"),
                                  "retrieval": (view.retrieval.model_dump(mode="json")
                                                if view.retrieval else None),
                                  "prepared_query": (view.prepared_query.model_dump(mode="json")
                                                     if view.prepared_query else None),
                                  "options": view.options, "variant": v.id},
                                 variant=v.id if v.config.varied_factor != "qa_model" else "")
        slim = out.model_dump(mode="json")
        slim["artifacts"] = {}
        self.contexts.put(sig, unit.qid, unit.ordering_index, a.name, "done",
                          {**base, "method_output": slim, "artifact_ref": ref})

    # ------------------------------------------------------------------ answer phase
    def answer_phase(self, unit: WorkUnit, qa_model: str) -> bool:
        """Answer every pending (variant, arm) of this unit with `qa_model`. Returns True if any
        record was written."""
        q = self._question(unit.qid)
        ordering = self.ordering(unit.qid, unit.ordering_index)
        options = apply(q, ordering)
        pending: list[tuple[Variant, ArmConfig, dict]] = []
        for v in self.variants:
            if qa_model not in v.config.models.qa_models:
                continue
            for a in self.arms:
                key = record_key(self.run_id, unit.qid, unit.ordering_index, a.name, qa_model, v.id)
                if self.records.has(key):
                    continue
                ctx = self.contexts.get(context_signature(v, self._variant_arm(v, a)),
                                        unit.qid, unit.ordering_index, a.name)
                if ctx is not None:
                    pending.append((v, a, ctx))
        # Every method's answer in one batch (2 LLM calls instead of 2 per method); a strict-
        # latency run (Exp 4) answers each method on its own, so each gets its own QA time.
        ready = [n for n, (_, _, ctx) in enumerate(pending) if ctx["status"] == "done"]
        groups = [[n] for n in ready] if self.cfg.strict_latency else ([ready] if ready else [])
        answers: dict[int, QAResult | Exception] = {}
        t_qa = time.perf_counter()
        for group in groups:
            outs = {n: MethodOutput.model_validate(pending[n][2]["method_output"]) for n in group}
            try:
                with self._isolated(pending[group[0]][0], pending[group[0]][1].name):
                    res = answer_questions(self.hub.llm(qa_model), self.prompts,
                                           [(outs[n].qa_prompt, outs[n].context) for n in group],
                                           q.text, options, self.cfg.generation.max_new_tokens,
                                           self.cfg.seed)
                answers.update(zip(group, res))
            except Exception as e:
                log.exception("QA failed for %s/%d", unit.qid, unit.ordering_index)
                answers.update({n: e for n in group})
        if ready and qa_model == self.cfg.models.pipeline_llm:
            for n in ready:
                v, a, _ = pending[n]
                r = answers.get(n)
                if isinstance(r, QAResult) and a.name in ("P0", "P"):
                    log.info("%s: qa %s, answer extraction %s -> %s",
                             self._tag(unit, v, a.name), _dur(r.latency.get("qa", 0.0)),
                             _dur(r.latency.get("answer_extraction", 0.0)),
                             r.parsed_option or "no answer")
            log.info("%s: answered %s in %s", self._tag(unit),
                     ", ".join(dict.fromkeys(pending[n][1].name for n in ready)),
                     _dur(time.perf_counter() - t_qa))
        for n, (v, a, ctx) in enumerate(pending):
            rec = self._record(unit, v, a, qa_model, ctx, q, options, ordering, answers.get(n))
            with self._lock:
                self.records.append(rec)
                self._score(rec)
        return bool(pending)

    def _pending_answers(self, unit: WorkUnit, qa_model: str) -> bool:
        return any(not self.records.has(record_key(self.run_id, unit.qid, unit.ordering_index,
                                                   a.name, qa_model, v.id))
                   for v in self.variants if qa_model in v.config.models.qa_models
                   for a in self.arms)

    def _score(self, rec: PredictionRecord) -> None:
        """Running accuracy for the progress log only (after the record is written)."""
        progress = getattr(self, "progress", None)
        if progress is None or rec.run_id != self.run_id:
            return
        if getattr(self, "_scorer", None) is None:
            from claimsqa.eval.scoring import RunningScorer
            self._scorer = RunningScorer(self.datasets)
        label = rec.arm
        if len(self.qa_models()) > 1:
            label += f"[{rec.qa_model.split('-')[0]}]"
        if rec.variant and len(self.variants) > 1 and not rec.variant.startswith("qa="):
            label += f"@{rec.variant}"
        progress.score(label, self._scorer(rec))

    def _record(self, unit: WorkUnit, v: Variant, a: ArmConfig, qa_model: str, ctx: dict, q,
                options: dict[str, str], ordering,
                res: QAResult | Exception | None = None) -> PredictionRecord:
        common: dict[str, Any] = dict(
            run_id=self.run_id, qid=unit.qid, ordering_index=unit.ordering_index, arm=a.name,
            qa_model=qa_model, variant=v.id, member=self.opts.member, dataset=q.dataset,
            topic=q.topic, retrieval_ref=ctx.get("retrieval_ref"))
        if ctx["status"] != "done":
            return PredictionRecord(**common, status=ctx["status"],
                                    error_message=ctx.get("error"),
                                    latency=dict(ctx.get("shared_latency", {})))
        out = MethodOutput.model_validate(ctx["method_output"])
        if res is None or isinstance(res, Exception):
            return PredictionRecord(**common, status="error", error_message=f"QA failed: {res}",
                                    method_output_ref=ctx.get("artifact_ref"))
        latency = {**ctx.get("shared_latency", {}), **out.stage_timings, **res.latency}
        latency.pop("context", None)
        context_total = out.stage_timings.get("context", 0.0)
        latency["context_build"] = round(context_total + sum(
            v_ for k, v_ in out.stage_timings.items() if k != "context"), 6)
        latency["end_to_end"] = round(sum(ctx.get("shared_latency", {}).values())
                                      + latency["context_build"] + sum(res.latency.values()), 6)
        return PredictionRecord(
            **common, method_output_ref=ctx.get("artifact_ref"), prompt=res.prompt,
            prompt_tokens=res.prompt_tokens, raw_output=res.raw_output,
            extraction_raw=res.extraction_raw, parsed_option=res.parsed_option,
            parsed_option_original=map_back(res.parsed_option, ordering),
            latency={k: round(float(x), 6) for k, x in latency.items()}, tokens=res.tokens,
            cache_hits=sorted(set(out.cache_hits) | set(res.cached)), flags=out.flags,
            stats={**out.stats, "context_tokens": out.context_tokens}, status="done")
