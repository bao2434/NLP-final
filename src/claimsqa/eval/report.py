"""Reports from saved records only (FR-026, SC-006): accuracy, latency, win/loss, P_0 vs P,
accuracy vs latency, graph statistics, coverage, provenance (constitution Gate 2)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from claimsqa.config.schema import ExperimentConfig
from claimsqa.config.variants import expand
from claimsqa.eval.scoring import score, write_scored
from claimsqa.records.schemas import RunManifest
from claimsqa.records.store import RecordStore


class ReportError(RuntimeError):
    pass


def expected_count(manifest: RunManifest) -> int:
    cfg = ExperimentConfig.model_validate(manifest.resolved_config)
    per_unit = sum(len(v.config.models.qa_models) for v in expand(cfg)) * len(cfg.arms)
    n_q = len(manifest.shard["qids"]) if manifest.shard and manifest.shard.get("qids") \
        else manifest.question_count
    return n_q * cfg.orderings * per_unit


def _label(row: pd.Series) -> str:
    return row["arm"] if not row["variant"] else f"{row['arm']}[{row['variant']}]"


def to_frame(scored: list[dict]) -> pd.DataFrame:
    rows = []
    for d in scored:
        lat = d.get("latency") or {}
        st = d.get("stats") or {}
        rows.append({"qid": d["qid"], "ordering": d["ordering_index"], "arm": d["arm"],
                     "variant": d.get("variant", ""), "qa_model": d["qa_model"],
                     "dataset": d["dataset"], "topic": d.get("topic"), "status": d["status"],
                     "parsed": d.get("parsed_option") is not None, "correct": bool(d["correct"]),
                     "end_to_end": lat.get("end_to_end"), "retrieval_ref": d.get("retrieval_ref"),
                     "member": d.get("member"),
                     **{f"lat_{k}": v for k, v in lat.items() if k != "end_to_end"},
                     **{f"stat_{k}": v for k, v in st.items() if isinstance(v, (int, float))}})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["label"] = df.apply(_label, axis=1)
        if df["qa_model"].nunique() > 1 and (df["variant"] == "").all():
            df["label"] = df["label"] + "@" + df["qa_model"]
    return df


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    per_ord = (df.groupby(["label", "dataset", "ordering"])["correct"].mean()
               .rename("accuracy").reset_index())
    avg = per_ord.groupby(["label", "dataset"])["accuracy"].mean().rename("accuracy_avg")
    wide = per_ord.pivot_table(index=["label", "dataset"], columns="ordering", values="accuracy")
    wide.columns = [f"acc_ord{c}" for c in wide.columns]
    counts = df.groupby(["label", "dataset"]).agg(
        n=("correct", "size"), parse_failures=("parsed", lambda s: int((~s).sum())),
        retrieval_failures=("status", lambda s: int((s == "failed_retrieval").sum())),
        errors=("status", lambda s: int((s == "error").sum())))
    return pd.concat([avg, wide, counts], axis=1).reset_index()


def topic_table(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["topic"].notna()]
    if sub.empty:
        return pd.DataFrame()
    per_ord = sub.groupby(["label", "topic", "ordering"])["correct"].mean().reset_index()
    return per_ord.groupby(["label", "topic"])["correct"].mean().rename("accuracy_avg").reset_index()


def latency_table(df: pd.DataFrame) -> pd.DataFrame:
    done = df[df["status"] == "done"]
    stage_cols = [c for c in done.columns if c.startswith("lat_")]
    agg = done.groupby("label").agg(mean_end_to_end=("end_to_end", "mean"),
                                    median_end_to_end=("end_to_end", "median"))
    if stage_cols:
        agg = agg.join(done.groupby("label")[stage_cols].mean())
    return agg.reset_index()


def stage_latency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per method (and variant) and stage: mean, median and 90th percentile seconds, plus the
    end-to-end time. For the latency experiment (Exp 4), where every stage time is the stage's
    own compute (one question at a time, models preloaded, waiting excluded)."""
    done = df[df["status"] == "done"]
    stage_cols = [c for c in done.columns if c.startswith("lat_")] + ["end_to_end"]
    rows = []
    for label, g in done.groupby("label"):
        for c in stage_cols:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            if vals.empty:
                continue
            rows.append({"label": label, "stage": c.removeprefix("lat_"), "n": len(vals),
                         "mean_s": round(vals.mean(), 3), "median_s": round(vals.median(), 3),
                         "p90_s": round(vals.quantile(0.9), 3)})
    return pd.DataFrame(rows)


def winloss(df: pd.DataFrame, a: str, b: str) -> dict[str, int]:
    pa = df[df["label"] == a].set_index(["qid", "ordering"])["correct"]
    pb = df[df["label"] == b].set_index(["qid", "ordering"])["correct"]
    j = pd.concat([pa.rename("a"), pb.rename("b")], axis=1, join="inner")
    return {"pairs": int(len(j)), f"{a}_wins": int((j["a"] & ~j["b"]).sum()),
            f"{b}_wins": int((~j["a"] & j["b"]).sum()), "both_correct": int((j["a"] & j["b"]).sum()),
            "both_wrong": int((~j["a"] & ~j["b"]).sum())}


def paired_diff(df: pd.DataFrame, a: str = "P0", b: str = "P") -> pd.DataFrame:
    rows = []
    for ds, g in df.groupby("dataset"):
        pa = g[g["label"] == a].set_index(["qid", "ordering"])
        pb = g[g["label"] == b].set_index(["qid", "ordering"])
        idx = pa.index.intersection(pb.index)
        if len(idx) == 0:
            continue
        rows.append({"dataset": ds, "pairs": len(idx),
                     f"acc_{a}": pa.loc[idx, "correct"].mean(),
                     f"acc_{b}": pb.loc[idx, "correct"].mean(),
                     "acc_diff": (pa.loc[idx, "correct"].astype(float)
                                  - pb.loc[idx, "correct"].astype(float)).mean(),
                     "latency_diff_mean": (pa.loc[idx, "end_to_end"]
                                           - pb.loc[idx, "end_to_end"]).mean()})
    return pd.DataFrame(rows)


def graph_stats(df: pd.DataFrame, expected: int, done_units: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, g in df[df["status"] == "done"].groupby("label"):
        if "stat_component_claims_max" not in g or g["stat_component_claims_max"].isna().all():
            continue
        out[label] = {"component_claims_mean": float(g["stat_component_claims_mean"].mean()),
                      "component_claims_max": float(g["stat_component_claims_max"].max()),
                      "layers_max": float(g.get("stat_n_layers_max", pd.Series([0])).max()),
                      "prompt5_calls_per_unit": float(g.get("stat_prompt5_calls",
                                                            pd.Series([0])).mean())}
    done = df[df["status"] == "done"]
    if not done.empty:
        per_unit = done.groupby(["qid", "ordering"])["end_to_end"].sum().mean()
        records_per_unit = max(1, len(df) / max(1, df.groupby(["qid", "ordering"]).ngroups))
        remaining_units = max(0, expected - len(df)) / records_per_unit
        out["projection"] = {"mean_seconds_per_unit": float(per_unit),
                             "remaining_units": float(remaining_units),
                             "projected_gpu_hours_remaining": float(per_unit * remaining_units / 3600),
                             "projected_gpu_hours_total": float(
                                 per_unit * (expected / records_per_unit) / 3600)}
    return out


def shared_retrieval_check(df: pd.DataFrame) -> dict[str, Any]:
    sub = df[df["retrieval_ref"].notna()]
    bad = []
    for key, g in sub.groupby(["qid", "ordering", "variant"]):
        if g["retrieval_ref"].nunique() > 1:
            bad.append(list(key))
    return {"passed": not bad, "violations": bad[:20], "n_violations": len(bad)}


def provenance(m: RunManifest) -> dict[str, Any]:
    return {"run_id": m.run_id, "experiment": m.experiment, "config_hash": m.config_hash,
            "config_hash_no_shard": m.config_hash_no_shard,
            "models": {k: {"repo": v.get("repo"), "revision": v.get("revision"),
                           "precision": v.get("precision")} for k, v in m.models.items()},
            "corpus_versions": m.corpus_versions, "index_backends": m.index_hashes,
            "seed": m.seed, "orderings": m.orderings, "question_list": m.question_list,
            "question_list_hash": m.question_list_hash, "question_count": m.question_count,
            "dataset_files": m.dataset_files, "deviations": m.deviations,
            "code_version": m.code_version, "hardware": m.hardware,
            "members": m.model_extra.get("members") if m.model_extra else None}


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return "" if math.isnan(x) else f"{x:.4f}"
    return str(x)


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def build_report(run_dir: str | Path, data_dir: str | Path, partial: bool = False,
                 warnings: list[str] | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    m = RunManifest.model_validate_json((run_dir / "manifest.json").read_text(encoding="utf-8"))
    records = list(RecordStore(run_dir).iter_records())
    if not records:
        raise ReportError(f"no records in {run_dir}")
    expected = expected_count(m)
    complete = len(records) >= expected
    if not complete and not partial:
        raise ReportError(f"run incomplete ({len(records)}/{expected} records); use --partial")
    scored = score(records, data_dir)
    write_scored(scored, run_dir)
    df = to_frame(scored)
    check = shared_retrieval_check(df)
    if not check["passed"]:
        raise ReportError(f"shared-retrieval check failed for {check['n_violations']} units "
                          f"(e.g. {check['violations'][:3]}); arms did not share retrieval")
    cfg = ExperimentConfig.model_validate(m.resolved_config)
    out_dir = run_dir / "report"
    out_dir.mkdir(exist_ok=True)
    acc = accuracy_table(df)
    acc.to_csv(out_dir / "accuracy.csv", index=False)
    topics = topic_table(df)
    if not topics.empty:
        topics.to_csv(out_dir / "accuracy_topics.csv", index=False)
    lat = latency_table(df)
    lat.to_csv(out_dir / "latency.csv", index=False)
    # Only the latency experiment (strict_latency: Exp 4) measures each question on its own; the
    # other runs process several questions at once, so their times include shared GPU batches.
    strict = cfg.strict_latency
    stages = stage_latency_table(df) if strict else pd.DataFrame()
    if strict:
        stages.to_csv(out_dir / "latency_stages.csv", index=False)
    labels = sorted(df["label"].unique())
    wl = {}
    for a, b in itertools.combinations(labels, 2):
        wl[f"{a}_vs_{b}"] = winloss(df, a, b)
        pd.DataFrame([wl[f"{a}_vs_{b}"]]).to_csv(out_dir / f"winloss_{a}_vs_{b}.csv".replace(
            "/", "_"), index=False)
    p0p = paired_diff(df) if {"P0", "P"} <= set(labels) else pd.DataFrame()
    p0p.to_csv(out_dir / "p0_vs_p.csv", index=False)
    overall = df.groupby("label").agg(accuracy=("correct", "mean"), n=("correct", "size"))
    acc_lat = overall.join(lat.set_index("label")[["mean_end_to_end"]]).reset_index()
    gstats = graph_stats(df, expected, len(records))
    extra: dict[str, Any] = {}
    if cfg.varied_factor == "qa_model":
        t = df.groupby(["variant", "arm"])["correct"].mean().unstack("arm")
        if {"B0", "P"} <= set(t.columns):
            t["gain"] = t["P"] - t["B0"]
        if {"P0", "P"} <= set(t.columns):
            t["P_minus_P0"] = t["P"] - t["P0"]
        extra["exp2_models"] = t.reset_index()
    elif cfg.varied_factor in ("corpus_level", "k"):
        t = df.groupby(["variant", "arm"]).agg(accuracy=("correct", "mean"),
                                               n=("correct", "size"),
                                               mean_latency=("end_to_end", "mean"),
                                               median_latency=("end_to_end", "median"))
        stage_cols = [c for c in df.columns if c.startswith("lat_")]
        if stage_cols and strict:
            t = t.join(df.groupby(["variant", "arm"])[stage_cols].mean())
        extra[f"by_{cfg.varied_factor}"] = t.reset_index()
    coverage = "complete" if complete else f"partial {len(records)}/{expected}"
    source = "full datasets" if m.question_list == "full" else f"subset {m.question_list}"
    prov = provenance(m)
    report = {"provenance": prov, "coverage": coverage, "data_source": source,
              "orderings_averaged": cfg.orderings, "shared_retrieval_check": check,
              "warnings": warnings or [], "accuracy": acc.to_dict(orient="records"),
              "accuracy_topics": topics.to_dict(orient="records"),
              "latency": lat.to_dict(orient="records"), "winloss": wl,
              "latency_comparable": strict,
              "latency_stages": stages.to_dict(orient="records"),
              "p0_vs_p": p0p.to_dict(orient="records"),
              "accuracy_vs_latency": acc_lat.to_dict(orient="records"),
              "graph_stats": gstats,
              **{k: v.to_dict(orient="records") for k, v in extra.items()}}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str),
                                         encoding="utf-8")
    md = [f"# Report: {m.experiment} (`{m.run_id}`)\n",
          f"- Coverage: **{coverage}**; data: {source}; orderings averaged: {cfg.orderings}",
          f"- Config hash: `{m.config_hash[:12]}`; seed {m.seed}; question list hash "
          f"`{m.question_list_hash[:12]}` ({m.question_count} questions)",
          "- Models: " + ", ".join(f"{k} = {v.get('repo')}@{(v.get('revision') or '?')[:10]}"
                                   for k, v in m.models.items()),
          "- Corpus: " + ", ".join(f"{k} {str(v.get('content_hash'))[:10]}"
                                   for k, v in m.corpus_versions.items()),
          f"- Shared-retrieval check: {'passed' if check['passed'] else 'FAILED'}",
          "- Deviations: " + "; ".join(m.deviations)]
    for w in warnings or []:
        md.append(f"- **Warning:** {w}")
    md += ["\n## Accuracy\n", md_table(acc)]
    if not topics.empty:
        md += ["\n## Accuracy by MMLU topic\n", md_table(topics)]
    if strict:
        md += ["\n## Latency (seconds; one question at a time, models preloaded, waiting "
               "excluded; cache hits charged their measured compute time)\n", md_table(lat),
               "\n## Latency per stage (seconds)\n", md_table(stages),
               "\n## Accuracy vs latency\n", md_table(acc_lat)]
    else:
        md += ["\n## Latency (seconds) - NOT comparable\n",
               "Several questions ran at once and shared GPU batches, so these times depend on "
               "what ran alongside. They only show roughly where time goes. For latency, use the "
               "latency experiment (Exp 4).\n", md_table(lat)]
    if not p0p.empty:
        md += ["\n## P_0 vs P (paired)\n", md_table(p0p)]
    for k, v in extra.items():
        md += [f"\n## {k}\n", md_table(v)]
    md += ["\n## Win/loss\n", md_table(pd.DataFrame([{"pair": k, **v} for k, v in wl.items()]))]
    if gstats:
        md += ["\n## Graph statistics and projection\n", "```json",
               json.dumps(gstats, indent=2), "```"]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
