"""Small builders shared by unit tests."""
from claimsqa.records.schemas import Claim, RetrievedChunk, Triple


def claim(cid, s, p, o, rel=0.5, doc="d1", text=None):
    return Claim(claim_id=cid, text=text or f"{s} {p} {o}.", source_document_id=doc,
                 retrieved_chunk_id=f"src:{doc}:0", extraction_pass=1,
                 triple=Triple(subject=s, predicate=p, object=o, method="direct"), relevance=rel)


def chunk(cid, doc, text, source="textbooks", rank=1, title="T"):
    return RetrievedChunk(chunk_id=cid, doc_id=doc, source=source, title=title, rank=rank,
                          score=1.0, text=text)
