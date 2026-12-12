LOCAL_SOURCES = ("wiki_simple", "textbooks", "statpearls")
DENSE_SOURCES = ("textbooks", "statpearls")   # BM25 + dense + RRF; Wikipedia is BM25 only
# Paper App. A.1: SentenceSplitter(1000, 200) for Wikipedia and textbooks; StatPearls is already
# chunked by MedRAG's script (only the final <=1024-token split applies).
CHUNKING_METHOD = {"wiki_simple": "sentence", "textbooks": "sentence", "statpearls": "none"}

LEVELS: dict[str, tuple[str, ...]] = {
    "L1": ("wiki_simple",),
    "L2": ("wiki_simple", "textbooks"),
    "L3": ("wiki_simple", "textbooks", "statpearls"),
    "L4": ("wiki_simple", "textbooks", "statpearls", "pubmed"),
    # Decided scope (docs/experiment-scope.md): Simple Wikipedia and StatPearls dropped.
    "T": ("textbooks",),
    "TP": ("textbooks", "pubmed"),
}
LEVEL_NAMES = tuple(LEVELS)


def sources_for(level: str) -> tuple[str, ...]:
    if level not in LEVELS:
        raise ValueError(f"unknown corpus level {level!r}")
    return LEVELS[level]
