"""Per-question Markdown trace from saved records and artifacts (no model loaded)."""

from __future__ import annotations

import json
from pathlib import Path

from claimsqa.records.store import ArtifactStore, RecordStore


def _scored(run_dir: Path) -> dict[tuple, bool]:
    p = run_dir / "scored.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[(d["qid"], d["ordering_index"], d["arm"], d["qa_model"], d.get("variant", ""))] = d["correct"]
    return out


def trace(run_dir: str | Path, qid: str, ordering: int | None = None,
          arm: str | None = None) -> str:
    run_dir = Path(run_dir)
    arts = ArtifactStore(run_dir)
    correct = _scored(run_dir)
    recs = [r for r in RecordStore(run_dir).iter_records()
            if r.qid == qid and (ordering is None or r.ordering_index == ordering)
            and (arm is None or r.arm == arm)]
    if not recs:
        return f"No records for {qid} (ordering={ordering}, arm={arm}).\n"
    out = [f"# Trace: {qid}\n"]
    for r in sorted(recs, key=lambda r: (r.ordering_index, r.arm, r.variant, r.qa_model)):
        key = (r.qid, r.ordering_index, r.arm, r.qa_model, r.variant)
        out.append(f"## Ordering {r.ordering_index} · arm {r.arm}"
                   f"{' · ' + r.variant if r.variant else ''} · QA {r.qa_model}\n")
        out.append(f"- Status: {r.status}{' — ' + r.error_message if r.error_message else ''}")
        out.append(f"- Parsed option: {r.parsed_option} (original letter "
                   f"{r.parsed_option_original}); correct: {correct.get(key, 'not scored')}")
        out.append("- Latency (s): " + ", ".join(f"{k}={v:.3f}" for k, v in r.latency.items()))
        out.append(f"- Flags: {', '.join(r.flags) or '-'}; cache hits: "
                   f"{', '.join(r.cache_hits) or '-'}\n")
        art = arts.get(r.method_output_ref) if r.method_output_ref else None
        if art:
            pq = art.get("prepared_query") or {}
            if pq:
                out += ["### Query preparation", f"- Rewritten: {pq.get('rewritten_question')}",
                        f"- HyDE choice (logged only): {pq.get('hyde_choice')}\n"]
            ret = art.get("retrieval") or {}
            titles: dict[str, str] = {}
            if ret:
                out.append(f"### Retrieval ({ret.get('corpus_level')}, PubMed "
                           f"{ret.get('pubmed_status')})")
                for h in ret.get("hits", []):
                    titles[h["doc_id"]] = h.get("title", "")
                    out.append(f"- [{h['source']} rank {h['rank']}] `{h['chunk_id']}` "
                               f"{h.get('title', '')} (score {h.get('score', 0):.3f})")
                out.append("")
            mo = art.get("method_output", {})
            a = mo.get("artifacts", {})
            claims = a.get("claims") or []
            if claims:
                out.append("### Claims")
                for c in claims[:200]:
                    doc = c.get("source_document_id") or c.get("doc_id")
                    t = c.get("triple")
                    trip = (f" → ({t['subject']} | {t['predicate']} | {t['object']}; {t['method']})"
                            if isinstance(t, dict) and t else "")
                    out.append(f"- `{c['claim_id']}` [doc {doc}: {titles.get(doc, '')}] "
                               f"rel={c.get('relevance')}: {c['text']}{trip}")
                out.append("")
            if a.get("entities"):
                out.append(f"### Entities ({len(a['entities'])})")
                out.append(", ".join(f"{e['canonical']} ({len(e['surface_forms'])})"
                                     for e in a["entities"][:100]) + "\n")
            if a.get("graph"):
                g = a["graph"]
                out.append(f"### Graph: {len(g['nodes'])} entities, {len(g['edges'])} claim edges\n")
            rs = a.get("root_selection")
            if rs:
                out.append(f"### Roots ({rs['strategy']}, k={rs['k']})")
                for root in rs["roots"]:
                    out.append(f"- #{root['rank']} `{root['claim_id']}` score {root['score']}")
                if rs.get("pruned"):
                    out.append(f"- pruned (no refill): {', '.join(rs['pruned'])}")
                out.append("")
            for s in a.get("root_summaries") or []:
                out.append(f"#### Root summary `{s['root_claim_id']}` "
                           f"(layers {len(s['layers'])}, stats {s['stats']})\n{s['summary']}\n")
            if mo.get("attribution"):
                out.append("### Source attribution\n" + ", ".join(mo["attribution"]) + "\n")
        out += ["### Final prompt", "```", r.prompt or "", "```", "### Raw output", "```",
                r.raw_output or "", "```", f"Extraction: `{r.extraction_raw}`\n"]
    return "\n".join(out) + "\n"
