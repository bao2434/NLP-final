"""StatPearls hierarchical chunking: a port of MedRAG's `src/data/statpearls.py`
(github.com/Teddy-XiongGZ/MedRAG, public domain, NCBI), which the paper used.

Each article (.nxml from the NCBI Bookshelf dump) becomes snippets titled
"<article> -- <section> [-- <subsection>]": one per paragraph, with short paragraphs (<200 chars)
and lists merged into the previous snippet while it stays under 1000 chars. Snippet text is
MedRAG's `contents` (title + content). The logic is kept line for line, except that a section
without a <title> no longer crashes the build.

Output: {raw_dir}/statpearls/<article>.jsonl, one snippet per line:
{"id", "title", "content", "contents", "article"}.
"""

from __future__ import annotations

import io
import json
import logging
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)

STATPEARLS_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
DONE = "_complete.json"


def ends_with_ending_punctuation(s: str) -> bool:
    return any(s.endswith(char) for char in (".", "?", "!"))


def concat(title: str, content: str) -> str:
    if ends_with_ending_punctuation(title.strip()):
        return title.strip() + " " + content.strip()
    return title.strip() + ". " + content.strip()


def extract_text(element: ET.Element) -> str:
    text = (element.text or "").strip()
    for child in element:
        text += (" " if len(text) else "") + extract_text(child)
        if child.tail and len(child.tail.strip()) > 0:
            text += (" " if len(text) else "") + child.tail.strip()
    return text.strip()


def is_subtitle(element: ET.Element) -> bool:
    if element.tag != "p":
        return False
    if len(list(element)) != 1:
        return False
    if list(element)[0].tag != "bold":
        return False
    if list(element)[0].tail and len(list(element)[0].tail.strip()) > 0:
        return False
    return True


def _snippet(id_: str, title: str, content: str) -> dict:
    return {"id": id_, "title": title, "content": content, "contents": concat(title, content)}


def extract(root: ET.Element, fname: str) -> list[dict]:
    """MedRAG's extract(): hierarchical snippets of one StatPearls article."""
    title_el = root.find(".//title")
    title = (title_el.text or "") if title_el is not None else fname
    saved: list[dict] = []
    j = 0
    for sec in root.findall(".//sec"):
        st = sec.find("./title")
        sec_title = (st.text or "").strip() if st is not None else ""
        prefix = " -- ".join([title, sec_title])
        last_text: str | None = None
        last_json: dict | None = None
        last_node: ET.Element | None = None
        for ch in sec:
            if is_subtitle(ch):
                last_text = None
                last_json = None
                sub_title = extract_text(ch)
                prefix = " -- ".join(prefix.split(" -- ")[:2] + [sub_title])
            elif ch.tag == "p":
                curr_text = extract_text(ch)
                if (len(curr_text) < 200 and last_text is not None and last_json is not None
                        and len(last_text + curr_text) < 1000):
                    last_text = " ".join([last_json["content"], curr_text])
                    last_json = _snippet(last_json["id"], last_json["title"], last_text)
                    saved[-1] = last_json
                else:
                    last_text = curr_text
                    last_json = _snippet("_".join([fname, str(j)]), prefix, curr_text)
                    saved.append(last_json)
                    j += 1
            elif ch.tag == "list":
                list_text = [extract_text(c) for c in ch]
                if (last_text is not None and last_json is not None
                        and len(" ".join(list_text) + last_text) < 1000):
                    last_text = " ".join([last_json["content"]] + list_text)
                    last_json = _snippet(last_json["id"], last_json["title"], last_text)
                    saved[-1] = last_json
                elif len(" ".join(list_text)) < 1000:
                    last_text = " ".join(list_text)
                    last_json = _snippet("_".join([fname, str(j)]), prefix, last_text)
                    saved.append(last_json)
                    j += 1
                else:
                    last_text = None
                    last_json = None
                    for c in list_text:
                        saved.append(_snippet("_".join([fname, str(j)]), prefix, c))
                        j += 1
            if last_node is not None and is_subtitle(last_node):
                prefix = " -- ".join([title, sec_title])
            last_node = ch
    return saved


def _write_article(out_dir: Path, fname: str, xml_bytes: bytes) -> int:
    snippets = extract(ET.fromstring(xml_bytes), fname)
    if snippets:
        with open(out_dir / f"{fname}.jsonl", "w", encoding="utf-8") as f:
            for s in snippets:
                f.write(json.dumps({**s, "article": fname}, ensure_ascii=False) + "\n")
    return len(snippets)


def _iter_nxml(src: Path | io.IOBase) -> Iterator[tuple[str, bytes]]:
    """(article name, xml bytes) from a directory of .nxml files or a .tar.gz (path or stream)."""
    if isinstance(src, Path) and src.is_dir():
        for p in sorted(src.rglob("*.nxml")):
            yield p.stem, p.read_bytes()
        return
    tf = (tarfile.open(src, mode="r|gz") if isinstance(src, Path)
          else tarfile.open(fileobj=src, mode="r|gz"))
    with tf:
        for m in tf:  # streamed: nothing is extracted to disk
            if m.isfile() and m.name.endswith(".nxml"):
                f = tf.extractfile(m)
                if f is not None:
                    yield Path(m.name).stem, f.read()


def build_snippets(src: Path | io.IOBase, out_dir: Path) -> dict:
    """Chunk every article into {out_dir}/<article>.jsonl (skips if already complete)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / DONE
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    n_articles = n_snippets = 0
    for fname, data in _iter_nxml(src):
        try:
            k = _write_article(out_dir, fname, data)
        except ET.ParseError as e:
            log.warning("skipping %s: %s", fname, e)
            continue
        n_articles += k > 0
        n_snippets += k
    stats = {"articles": n_articles, "snippets": n_snippets, "chunker": "MedRAG statpearls.py"}
    done.write_text(json.dumps(stats), encoding="utf-8")
    log.info("StatPearls: %d articles -> %d snippets", n_articles, n_snippets)
    return stats


class _IterStream(io.RawIOBase):
    def __init__(self, it: Iterator[bytes]):
        self._it, self._buf = it, b""

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:  # type: ignore[override]
        while not self._buf:
            try:
                self._buf = next(self._it)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def download_statpearls(out_dir: Path, url: str = STATPEARLS_URL) -> dict:  # pragma: no cover
    """Stream the NCBI Bookshelf StatPearls dump and chunk it on the fly (no tarball on disk)."""
    import httpx

    if (out_dir / DONE).exists():
        return build_snippets(out_dir, out_dir)
    log.info("streaming %s", url)
    with httpx.stream("GET", url, timeout=600, follow_redirects=True,
                      headers={"User-Agent": "claimsqa-research-client"}) as r:
        r.raise_for_status()
        stream = io.BufferedReader(_IterStream(r.iter_bytes(1 << 20)), 1 << 20)
        return build_snippets(stream, out_dir)
