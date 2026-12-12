"""B0: no retrieval. The QA prompt omits the `Contexts:` line (qa_no_context.txt)."""

from __future__ import annotations

from claimsqa.methods.base import Method, MethodSettings, WorkUnitView, register_method
from claimsqa.records.schemas import MethodOutput


@register_method("no_retrieval")
class NoRetrieval(Method):
    Settings = MethodSettings
    needs_retrieval = False

    def build_context(self, unit: WorkUnitView) -> MethodOutput:
        return MethodOutput(method=self.name, settings_hash=self.settings.settings_hash(),
                            context="", context_tokens=0, qa_prompt="qa_no_context")
