"""Probe the GLKB API (and the NCBI full-text services) and save the response formats.

Usage (the key is never written to disk or printed):
    set GLKB_API_KEY=...          (PowerShell: $env:GLKB_API_KEY="...")
    python scripts/probe_glkb.py
or just run it and paste the key when asked (input is hidden).

Options:
    --base URL      GLKB API base (default https://glkb.dcmb.med.umich.edu/api)
    --route PATH    search route to try first (default search/semantic_search)
    --query TEXT    test query
    --out FILE      where to save the report (default glkb_probe_report.txt)

It tries: the API's own route list (OpenAPI docs), the search route with several ways of sending
the key, then NCBI ID Converter + BioC full text for one returned PMID. Share the report file;
every occurrence of the key in it is replaced by ***. Only the standard library is used.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

UA = "claimsqa-research-client"
IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"
BIOC = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{pmcid}/unicode"

KEY = ""
lines: list[str] = []


def out(s: str = "") -> None:
    s = s.replace(KEY, "***") if KEY else s
    print(s)
    lines.append(s)


def get(url: str, params: dict | None = None, headers: dict | None = None,
        timeout: float = 30) -> tuple[int | None, str, str]:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json",
                                               **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace") if e.fp else ""
        return e.code, e.headers.get("Content-Type", "") if e.headers else "", body
    except Exception as e:  # network error, timeout
        return None, "", f"{type(e).__name__}: {e}"


def describe(obj, indent: str = "  ", depth: int = 0, max_items: int = 2) -> None:
    """Print the structure: keys, types and short sample values."""
    pad = indent * depth
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:40]:
            if isinstance(v, (dict, list)):
                n = f" ({len(v)} items)" if isinstance(v, list) else ""
                out(f"{pad}{k}: {type(v).__name__}{n}")
                if depth < 5:
                    describe(v, indent, depth + 1, max_items)
            else:
                sv = json.dumps(v, ensure_ascii=False)
                out(f"{pad}{k}: {type(v).__name__} = {sv[:150]}{'...' if len(sv) > 150 else ''}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:max_items]):
            out(f"{pad}[{i}]")
            describe(v, indent, depth + 1, max_items)
        if len(obj) > max_items:
            out(f"{pad}... {len(obj) - max_items} more")
    else:
        out(f"{pad}{json.dumps(obj, ensure_ascii=False)[:150]}")


def show(title: str, status, ctype: str, body: str, raw_chars: int = 1500) -> object | None:
    out(f"\n=== {title}")
    out(f"status: {status}   content-type: {ctype}")
    try:
        data = json.loads(body)
    except ValueError:
        out("body (not JSON, first chars):")
        out(body[:raw_chars])
        return None
    out("structure:")
    describe(data)
    out("raw (first chars):")
    out(json.dumps(data, ensure_ascii=False)[:raw_chars])
    return data


def find_pmid(data) -> str | None:
    if isinstance(data, dict):
        for k in ("pmid", "PMID", "pubmed_id", "id"):
            if k in data and str(data[k]).strip().isdigit():
                return str(data[k]).strip()
        for v in data.values():
            p = find_pmid(v)
            if p:
                return p
    elif isinstance(data, list):
        for v in data:
            p = find_pmid(v)
            if p:
                return p
    return None


def main() -> int:
    global KEY
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://glkb.dcmb.med.umich.edu/api")
    ap.add_argument("--route", default="search/semantic_search")
    ap.add_argument("--query", default="insulin resistance in type 2 diabetes")
    ap.add_argument("--out", default="glkb_probe_report.txt")
    args = ap.parse_args()
    KEY = os.environ.get("GLKB_API_KEY", "").strip() or getpass.getpass("GLKB API key: ").strip()
    if not KEY:
        print("no key given")
        return 1
    base = args.base.rstrip("/")
    out(f"GLKB base: {base}   key: set ({len(KEY)} characters)")

    # 1. the API's own route list, if it publishes one (FastAPI/Swagger style)
    for path in ("openapi.json", "docs/openapi.json", "../openapi.json", "swagger.json"):
        url = urllib.parse.urljoin(base + "/", path)
        st, ct, body = get(url, headers={"Authorization": f"Bearer {KEY}"})
        if st == 200 and "json" in ct:
            try:
                spec = json.loads(body)
            except ValueError:
                continue
            out(f"\n=== route list from {url}")
            out(f"  basePath: {spec.get('basePath')}   servers: {spec.get('servers')}")

            def names(ps) -> list[str]:
                return [f"{q.get('name')}({q.get('in')})" for q in (ps or []) if isinstance(q, dict)]

            for p, ops in sorted(spec.get("paths", {}).items()):
                if not isinstance(ops, dict):
                    continue
                shared = names(ops.get("parameters"))  # path-level parameters (a list)
                for method, op in ops.items():
                    if not isinstance(op, dict):
                        continue
                    summary = str(op.get("summary") or op.get("description") or "")[:80]
                    out(f"  {method.upper():6} {p}  params={shared + names(op.get('parameters'))}"
                        f"  {summary}")
            sec = (spec.get("components", {}).get("securitySchemes")
                   or spec.get("securityDefinitions"))
            if sec:
                out(f"  security schemes: {json.dumps(sec)[:500]}")
            break
    else:
        out("\n(no OpenAPI route list found at the usual places)")

    # 2. the search route, with each way of sending the key
    url = f"{base}/{args.route.lstrip('/')}"
    q = {"query": args.query, "limit": 3}
    styles = [("Authorization: Bearer <key>", {"Authorization": f"Bearer {KEY}"}, {}),
              ("X-API-Key: <key>", {"X-API-Key": KEY}, {}),
              ("Authorization: <key>", {"Authorization": KEY}, {}),
              ("?api_key=<key>", {}, {"api_key": KEY}),
              ("no key", {}, {})]
    hit = None
    for name, headers, extra in styles:
        st, ct, body = get(url, {**q, **extra}, headers)
        data = show(f"GET {url}  [{name}]", st, ct, body, raw_chars=2500 if st == 200 else 600)
        if st == 200 and data is not None and hit is None:
            hit = data
            out(f"--> works with: {name}")
            break
    if hit is None:  # maybe POST with a JSON body
        body_json = json.dumps(q).encode()
        req = urllib.request.Request(url, data=body_json, method="POST", headers={
            "User-Agent": UA, "Content-Type": "application/json", "Accept": "application/json",
            "Authorization": f"Bearer {KEY}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                st, ct, body = r.status, r.headers.get("Content-Type", ""), r.read().decode()
        except urllib.error.HTTPError as e:
            st, ct, body = e.code, "", e.read().decode("utf-8", "replace") if e.fp else ""
        except Exception as e:
            st, ct, body = None, "", f"{type(e).__name__}: {e}"
        hit = show(f"POST {url} (JSON body, Bearer)", st, ct, body)
        if st != 200:
            hit = None

    # 3. NCBI: PMID -> PMCID -> BioC full text (no key, no email)
    pmid = find_pmid(hit) if hit is not None else None
    if pmid is None:
        out("\nno PMID found in a successful GLKB response; using PMID 33826819 for the NCBI test")
        pmid = "33826819"
    st, ct, body = get(IDCONV, {"ids": pmid, "format": "json", "tool": "claimsqa"})
    conv = show(f"NCBI ID Converter for PMID {pmid}", st, ct, body, raw_chars=600)
    pmcid = None
    if isinstance(conv, dict):
        for rec in conv.get("records", []):
            pmcid = rec.get("pmcid") or pmcid
    if pmcid:
        st, ct, body = get(BIOC.format(pmcid=pmcid), timeout=60)
        out(f"\n=== BioC full text for {pmcid}")
        out(f"status: {st}   content-type: {ct}   length: {len(body)} chars")
        try:
            data = json.loads(body)
            colls = data if isinstance(data, list) else [data]
            sections: dict[str, int] = {}
            for c in colls:
                for d in c.get("documents", []):
                    for p in d.get("passages", []):
                        s = str((p.get("infons") or {}).get("section_type", "?"))
                        sections[s] = sections.get(s, 0) + 1
            out(f"passages per section_type: {sections}")
        except ValueError:
            out(body[:500])
    else:
        out(f"PMID {pmid} is not in PMC (no PMCID): full text not available for it")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nreport saved to {args.out} (the key is replaced by ***). Send me that file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
