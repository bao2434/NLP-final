"""Merge members' outputs into one run per experiment (FR-035).

Rejects: different plan_id, duplicate members, overlapping or missing shards (unless partial),
config mismatch (hash without shard fields), prompt or corpus hash mismatch, duplicate record
keys. Differences in recorded model revisions only produce a warning (merge output + report).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from claimsqa.data.subsets import list_hash, sort_qids
from claimsqa.records.schemas import PredictionRecord, RunManifest
from claimsqa.records.store import read_jsonl_tolerant
from claimsqa.runner.workplan import find_path, load_plan, ordered_qids, select_qids


class MergeError(RuntimeError):
    pass


def _run_dirs(root: Path) -> dict[str, Path]:
    out = {}
    for m in sorted(root.rglob("manifest.json")):
        if "report" in m.parts:
            continue
        man = RunManifest.model_validate_json(m.read_text(encoding="utf-8"))
        out[man.run_id] = m.parent
    return out


def merge(plan_paths: list[str], input_dirs: list[str], out_dir: str | Path,
          data_dir: str | Path, partial: bool = False) -> tuple[list[Path], list[str]]:
    problems: list[str] = []
    warnings: list[str] = []
    if len(plan_paths) != len(input_dirs):
        raise MergeError("--plans and --inputs must have the same length (one per member)")
    plans = [load_plan(p) for p in plan_paths]
    if len({p.plan_id for p in plans}) != 1:
        problems.append(f"plans have different plan_id: {sorted({p.plan_id for p in plans})}")
    members = [p.member for p in plans]
    if len(set(members)) != len(members):
        problems.append(f"duplicate members: {members}")
    for attr in ("base_config", "config_overrides", "orderings", "required_accelerator"):
        if len({json.dumps(getattr(p, attr), sort_keys=True) for p in plans}) != 1:
            problems.append(f"plans differ in {attr}")

    # coverage per (experiment, dataset)
    coverage: dict[tuple[str, str], dict[str, str]] = {}
    samples: dict[str, object] = {}
    for plan, path in zip(plans, plan_paths):
        for item in plan.items:
            exp = str(find_path(item.experiment, Path(path)))
            if exp not in samples:   # the question sample the experiment config sets
                from claimsqa.config.loader import load_config
                samples[exp] = load_config(exp, base_path=find_path(plan.base_config, Path(path)))[0].sample
            for q in select_qids(item, data_dir, Path(path), samples[exp]):
                owner = coverage.setdefault((exp, item.dataset), {})
                if q in owner:
                    problems.append(f"{q} in {item.experiment} assigned to both {owner[q]} and "
                                    f"{plan.member}")
                owner[q] = plan.member
    covered: list[str] = []
    for (exp, ds), owner in sorted(coverage.items()):
        missing = [q for q in ordered_qids(ds, data_dir, samples.get(exp)) if q not in owner]
        if missing and not partial:
            problems.append(f"{exp} {ds}: {len(missing)} questions not covered by any plan "
                            f"(e.g. {missing[:3]})")
        covered += list(owner)

    # group run dirs by run id
    groups: dict[str, list[tuple[str, Path]]] = {}
    for member, d in zip(members, input_dirs):
        found = _run_dirs(Path(d))
        if not found:
            problems.append(f"no run directories found in {d} ({member})")
        for rid, rdir in found.items():
            groups.setdefault(rid, []).append((member, rdir))

    merged_dirs: list[Path] = []
    outputs: list[tuple[str, RunManifest, list[PredictionRecord], list[tuple[str, Path]]]] = []
    for rid, parts in sorted(groups.items()):
        mans = [(mem, RunManifest.model_validate_json((rd / "manifest.json").read_text(
            encoding="utf-8"))) for mem, rd in parts]
        ref = mans[0][1]
        for mem, m in mans[1:]:
            if m.config_hash_no_shard != ref.config_hash_no_shard:
                problems.append(f"{rid}: configuration of {mem} differs from {mans[0][0]}")
            if m.prompt_hashes != ref.prompt_hashes:
                problems.append(f"{rid}: prompt hashes of {mem} differ")
            if m.corpus_versions != ref.corpus_versions:
                problems.append(f"{rid}: corpus versions of {mem} differ")
            for name, info in m.models.items():
                other = ref.models.get(name, {})
                if other and info.get("revision") != other.get("revision"):
                    warnings.append(f"{rid}: model {name} revision differs between "
                                    f"{mans[0][0]} ({other.get('revision')}) and {mem} "
                                    f"({info.get('revision')})")
        records: list[PredictionRecord] = []
        keys: set[tuple] = set()
        for mem, rd in parts:
            for obj in read_jsonl_tolerant(rd / "records.jsonl"):
                r = PredictionRecord.model_validate(obj)
                if r.key() in keys:
                    problems.append(f"{rid}: duplicate record key {r.key()}")
                    continue
                keys.add(r.key())
                records.append(r.model_copy(update={"member": r.member or mem}))
        outputs.append((rid, ref, records, parts))

    if problems:
        raise MergeError("merge validation failed:\n  " + "\n  ".join(problems))

    out_root = Path(out_dir)
    for rid, ref, records, parts in outputs:
        dst = out_root / rid
        dst.mkdir(parents=True, exist_ok=True)
        with open(dst / "records.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(r.model_dump_json() + "\n")
        for _, rd in parts:
            if (rd / "artifacts").exists():
                shutil.copytree(rd / "artifacts", dst / "artifacts", dirs_exist_ok=True)
        exp_path = next((e for (e, _) in coverage if _matches(rid, e, ref)), "")
        qids = sort_qids(sorted({r.qid for r in records}))
        all_exp_qids = sort_qids(sorted({q for (e, _), owner in coverage.items()
                                         if _matches(rid, e, ref) for q in owner}))
        members_info = []
        for mem, rd in parts:
            m = RunManifest.model_validate_json((rd / "manifest.json").read_text(encoding="utf-8"))
            sq = (m.shard or {}).get("qids") or []
            members_info.append({"member": mem, "shard_items": (m.shard or {}).get("items"),
                                 "qid_list_hash": list_hash(sq), "n_qids": len(sq),
                                 "models": m.models, "sessions": len(m.sessions)})
        man = ref.model_copy(update={
            "question_list": "merged" if not partial else "merged-partial",
            "question_count": len(all_exp_qids) or len(qids),
            "question_list_hash": list_hash(all_exp_qids or qids),
            "shard": {"qids": all_exp_qids or qids}, "member": None,
            "sessions": [s for _, rd in parts for s in RunManifest.model_validate_json(
                (rd / "manifest.json").read_text(encoding="utf-8")).sessions]})
        data = man.model_dump(mode="json")
        data["members"] = members_info
        data["merge_warnings"] = [w for w in warnings if w.startswith(rid)]
        data["merged_from_experiment"] = exp_path
        (dst / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        if partial:
            (dst / "covered_qids.txt").write_text("\n".join(qids) + "\n", encoding="utf-8")
        merged_dirs.append(dst)
    return merged_dirs, warnings


def _matches(run_id: str, experiment_path: str, manifest: RunManifest) -> bool:
    """Does a plan item's experiment file belong to this run? Compare experiment names."""
    return _experiment_name(experiment_path) == manifest.experiment


_NAMES: dict[str, str | None] = {}


def _experiment_name(path: str) -> str | None:
    if path not in _NAMES:
        from claimsqa.config.loader import load_yaml
        try:
            _NAMES[path] = load_yaml(path).get("experiment")
        except Exception:
            _NAMES[path] = None
    return _NAMES[path]
