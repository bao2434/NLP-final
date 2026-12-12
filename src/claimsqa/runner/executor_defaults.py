"""Defaults shared by the CLI and the executor (kept import-light for the CLI)."""

# Questions processed at once on a GPU run. One vLLM call takes about as long as its longest
# output on a T4, so 3 questions per call give ~2-3x the throughput of one; more mainly adds
# KV-cache pressure (preemptions) and leaves more unfinished work when a session runs out.
DEFAULT_PARALLEL_GPU = 3
