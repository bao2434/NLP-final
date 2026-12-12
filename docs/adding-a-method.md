# Adding a method (e.g. RAPTOR)

A method turns one work unit (a question with one option ordering, plus the retrieval that every
arm shares) into a QA context. The runner handles everything else: retrieval, caching, timing,
answering with Prompt 7, answer extraction, records, artifacts and reports.

## 1. Write the module

Copy `src/claimsqa/methods/example_top3_chunks.py` to `src/claimsqa/methods/raptor.py`. Modules
in that package are discovered automatically. A module elsewhere can be loaded with
`--plugins path/to/raptor.py`.

```python
from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("raptor")
class Raptor(Method):
    class Settings(MethodSettings):      # every tunable value, with a default; unknown keys fail
        tree_depth: int = 3
        top_nodes: int = 10

    needs_retrieval = True               # False -> the unit gets no retrieval (like B0)

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        t = self.tools                   # shared, cached building blocks
        hits = unit.retrieval.hits       # identical for every arm of this unit
        with t.timer("tree_build"):      # stage timings appear in the latency report
            ...                          # t.generator, t.embedder, t.reranker, t.compressor, ...
        context = "..."
        return MethodOutput(method=self.name, settings_hash=self.settings.settings_hash(),
                            context=context, context_tokens=t.tokenizer.count(context),
                            artifacts={"tree": ...},     # saved per unit, shown by `trace`
                            stats={"n_nodes": ...})      # numeric stats are averaged in reports
```

## 2. Rules

1. Never read gold labels. The unit only carries the question and the options as displayed.
2. Use the shared retrieval as given. Do not search the corpus again.
3. Call models only through `self.tools`. Those calls are cached, and their timing is charged to
   the arm even on cache hits.
4. Keep the context within `tools.config.qa.max_context_tokens`. If it is longer, the runner
   truncates it and flags it `truncated`.
5. Put every setting in `Settings`. The settings hash goes into the record, so changing a
   setting never reuses stale results.

## 3. Run it

Add an arm to an experiment config, or override the arms with `--set`:

```yaml
arms:
  - {name: R, method: raptor, settings: {tree_depth: 3}}
```

```bash
python -m claimsqa list-methods                       # shows raptor and its settings
python -m claimsqa run --config configs/smoke_fake.yaml --set "arms=[{name: R, method: raptor}]"
```

Check it with `tests/integration/test_plugin.py`, which shows the full flow on CPU with fake
models.
