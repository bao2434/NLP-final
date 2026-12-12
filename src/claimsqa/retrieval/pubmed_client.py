"""PubMed / PMC client (research R7): GLKB semantic search -> PMID; NCBI ID converter -> PMCID;
BioC PMC full text -> semantic chunks. Bounded retries, backoff, rate limiting."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable

import httpx
import numpy as np

from claimsqa.config.schema import PubMedConfig
from claimsqa.corpora.chunking import Chunker
from claimsqa.runner.secrets import redact

log = logging.getLogger(__name__)


class PubMedError(RuntimeError):
    pass


class SchemaError(PubMedError):
    pass


def _first(d: dict, *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def parse_search_response(data: Any) -> list[dict]:
    """Accept a list of hits or {results|data|hits|articles: [...]}; each hit needs a PMID."""
    items = data
    if isinstance(data, dict):
        items = _first(data, "results", "data", "hits", "articles", "items")
        if items is None:
            raise SchemaError(f"unexpected search response keys: {sorted(data)[:10]}")
    if not isinstance(items, list):
        raise SchemaError("search response is not a list of hits")
    out = []
    for it in items:
        if isinstance(it, (list, tuple)):  # GLKB semantic_search: [pmid, title, abstract]
            if not it or not str(it[0]).strip():
                raise SchemaError("search hit without PMID")
            out.append({"pmid": str(it[0]).strip(),
                        "title": str(it[1]) if len(it) > 1 and it[1] is not None else "",
                        "abstract": str(it[2]) if len(it) > 2 and it[2] is not None else ""})
            continue
        if not isinstance(it, dict):
            raise SchemaError("search hit is neither an object nor a [pmid, title, abstract] list")
        src = it.get("_source") if isinstance(it.get("_source"), dict) else it
        pmid = _first(src, "pmid", "PMID", "pubmed_id", "id")
        if pmid is None:
            raise SchemaError(f"search hit without PMID: keys {sorted(src)[:10]}")
        out.append({"pmid": str(pmid), "title": str(_first(src, "title", "Title") or ""),
                    "abstract": str(_first(src, "abstract", "Abstract", "text", "content") or "")})
    return out


class PubMedClient:
    def __init__(self, cfg: PubMedConfig, embed: Callable[[list[str]], np.ndarray] | None = None,
                 transport: httpx.BaseTransport | None = None,
                 chunker: Chunker | None = None):
        self.cfg = cfg
        self.embed = embed
        # semantic chunking embeds with the same embedder as dense retrieval (bge-large)
        self.chunker = chunker or Chunker(embed=embed)
        if self.chunker.embed is None:
            self.chunker.embed = embed
        self.http = httpx.Client(timeout=cfg.timeout_s, transport=transport,
                                 headers={"User-Agent": "claimsqa-research-client"},
                                 follow_redirects=True)
        self._last = 0.0

    def _auth(self, url: str, params: dict | None) -> tuple[dict | None, dict]:
        """Add the GLKB API key to requests for base_url only (never to NCBI or other hosts)."""
        key = os.environ.get(self.cfg.api_key_env or "", "")
        if not key or not url.startswith(self.cfg.base_url.rstrip("/")):
            return params, {}
        headers = {}
        if self.cfg.api_key_param:
            params = {**(params or {}), self.cfg.api_key_param: key}
        elif self.cfg.api_key_header:
            headers[self.cfg.api_key_header] = f"{self.cfg.api_key_prefix}{key}"
        return params, headers

    def has_key(self) -> bool:
        return bool(os.environ.get(self.cfg.api_key_env or ""))

    def _get(self, url: str, params: dict | None = None) -> httpx.Response:
        if self.cfg.offline_only:
            raise PubMedError("pubmed.offline_only is set; network access disabled")
        params, headers = self._auth(url, params)
        err: Exception | None = None
        for attempt in range(max(1, self.cfg.retries)):
            wait = self.cfg.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.http.get(url, params=params, headers=headers)
                if r.status_code == 404:
                    return r
                if r.status_code in (401, 403):
                    hint = ("no API key set" if not self.has_key() else
                            "check pubmed.api_key_header / api_key_prefix / api_key_param")
                    raise PubMedError(f"GET {url} was refused ({r.status_code}): {hint}")
                r.raise_for_status()
                return r
            except httpx.HTTPError as e:
                err = e
                if attempt + 1 < self.cfg.retries:
                    time.sleep(min(8.0, 0.5 * 2 ** attempt))
        raise PubMedError(redact(f"GET {url} failed after {self.cfg.retries} attempts: {err}",
                                 self.cfg.api_key_env))

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        url = f"{self.cfg.base_url.rstrip('/')}/{self.cfg.search_route.lstrip('/')}"
        params = {**self.cfg.params, self.cfg.query_param: query, self.cfg.top_k_param: top_k}
        r = self._get(url, params)
        if r.status_code == 404:
            raise PubMedError(f"search route not found: {url}")
        return parse_search_response(r.json())[:top_k]

    def pmcid(self, pmid: str) -> str | None:
        r = self._get(self.cfg.idconv_url, {"ids": pmid, "format": "json", "tool": "claimsqa"})
        if r.status_code == 404:
            return None
        data = r.json()
        recs = data.get("records") if isinstance(data, dict) else None
        if not isinstance(recs, list):
            raise SchemaError("ID converter response has no 'records' list")
        for rec in recs:
            if rec.get("pmcid"):
                return str(rec["pmcid"])
        return None

    def full_text(self, pmcid: str) -> str | None:
        r = self._get(self.cfg.bioc_url.format(pmcid=pmcid))
        if r.status_code == 404 or not r.content.strip():
            return None
        try:
            data = r.json()
        except ValueError:
            return None  # BioC returns plain-text errors for non-OA articles
        docs = data if isinstance(data, list) else [data]
        texts = []
        for coll in docs:
            for doc in coll.get("documents", []) if isinstance(coll, dict) else []:
                for p in doc.get("passages", []):
                    section = str((p.get("infons") or {}).get("section_type", "")).upper()
                    if section in {"REF", "TABLE", "FIG", "COMP_INT", "AUTH_CONT", "ACK_FUND",
                                   "SUPPL", "ABBR"}:
                        continue
                    t = p.get("text")
                    if t:
                        texts.append(str(t))
        return "\n".join(texts) if texts else None

    def chunk_full_text(self, text: str) -> list[str]:
        """PMC full text: semantic chunking, then the final <=1024-token split."""
        return [t for t, _ in self.chunker.chunk(text, "semantic")]

    def chunk_abstract(self, text: str) -> list[str]:
        return [t for t, _ in self.chunker.chunk(text, "none")]

    def fetch(self, query: str, top_k: int = 3) -> dict:
        """GLKB search for the top abstracts; for each article in PMC, its BioC full text
        (which includes title and abstract) chunked semantically, else its abstract.
        Returns the stored form {status, chunking, docs:[...]}."""
        docs = []
        for rank, hit in enumerate(self.search(query, top_k), start=1):
            chunks: list[str] = []
            pmcid = None
            text_source = "abstract"
            try:
                pmcid = self.pmcid(hit["pmid"])
                if pmcid:
                    ft = self.full_text(pmcid)
                    if ft:
                        chunks = self.chunk_full_text(ft)
                        text_source = "pmc_fulltext"
            except PubMedError as e:  # abstract only; not a failure
                log.info("PMC full text unavailable for %s: %s", hit["pmid"], e)
            if not chunks and hit["abstract"].strip():
                chunks = self.chunk_abstract(hit["abstract"])
                text_source = "abstract"
            if self.cfg.max_chunks_per_doc:
                chunks = chunks[:self.cfg.max_chunks_per_doc]
            docs.append({"pmid": hit["pmid"], "title": hit["title"], "pmcid": pmcid,
                         "rank": rank, "text_source": text_source, "chunks": chunks})
        return {"status": "ok", "chunking": self.chunker.fingerprint_hash(), "docs": docs}

    def probe(self) -> dict[str, str]:
        """One live request per service; raises on failure."""
        out = {}
        hits = self.search("insulin resistance type 2 diabetes", 1)
        out["search"] = f"ok ({len(hits)} hit, pmid {hits[0]['pmid'] if hits else '-'})"
        pmid = hits[0]["pmid"] if hits else "31452104"
        pmc = self.pmcid(pmid)
        out["idconv"] = f"ok (pmcid {pmc})"
        if pmc:
            ft = self.full_text(pmc)
            out["bioc"] = (f"ok ({len(ft)} chars)" if ft else
                           "reachable; this article is not open access (abstract used)")
        return out
