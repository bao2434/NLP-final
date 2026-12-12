"""Extensibility demo and copy template for new methods (e.g. RAPTOR).

To add a method: copy this file into `claimsqa/methods/` (or pass it with `--plugins`), change the
name in `@register_method`, declare every tunable value in `Settings` with a default, build the
context from `unit` using `self.tools` (generator, embedder, reranker, claims, ...), and add an arm
`{name: X, method: <name>, settings: {...}}` to an experiment config. No other file changes.
"""

from __future__ import annotations

from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("example_top3_chunks")
class ExampleTop3Chunks(Method):
    class Settings(MethodSettings):
        n: int = 3

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        hits = (unit.retrieval.hits if unit.retrieval else [])[:self.settings.n]
        with self.tools.timer("context"):
            context = "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, start=1))
            n_tok = self.tools.tokenizer.count(context)
        return MethodOutput(method=self.name, settings_hash=self.settings.settings_hash(),
                            context=context, context_tokens=n_tok,
                            artifacts={"chunk_ids": [h.chunk_id for h in hits]},
                            attribution=sorted({h.doc_id for h in hits}))
