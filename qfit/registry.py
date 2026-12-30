# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ollama.com registry browsing — scraped HTML (the OCI registry has no
search/tag-listing endpoints). Same approach as QuantSieve's."""
from __future__ import annotations

import html as _html
import re

import httpx

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) QuantFit/0.1"}
TIMEOUT = 20

_TAG_LINK = r'([A-Za-z0-9][A-Za-z0-9._-]*)"'
_TAG_META = re.compile(
    r'font-mono">\s*([0-9a-f]{8,})</span>\s*•\s*'
    r'([\d.]+\s*[GMK]i?B)\s*•\s*([^<]*context window)?')


def _human_to_gb(s: str) -> float:
    m = re.match(r"([\d.]+)\s*([GMK])i?B", s.strip(), re.I)
    if not m:
        return 0.0
    v = float(m.group(1))
    return v * {"G": 1.0, "M": 1 / 1024, "K": 1 / 1024**2}[m.group(2).upper()]


def _ctx_to_tokens(s: str) -> int:
    """'131K context window'/'1M' -> tokens."""
    m = re.match(r"([\d.]+)\s*([KMB])?", (s or "").strip())
    if not m:
        return 0
    v = float(m.group(1))
    return int(v * {"K": 1e3, "M": 1e6, "B": 1e9}.get(m.group(2) or "", 1))


def search(q: str) -> list[dict]:
    """Search ollama.com — name, description, downloads, sizes, ctx, caps."""
    r = httpx.get("https://ollama.com/search", params={"q": q.strip()},
                  timeout=TIMEOUT, headers=UA)
    r.raise_for_status()
    out = []
    for li in re.findall(r"<li[^>]*>(.*?)</li>", r.text, re.S):
        a = re.search(r'<a href="/([^"]+)" class="group grid', li)
        if not a:
            continue
        href = a.group(1)
        name = href[len("library/"):] if href.startswith("library/") else href
        desc = re.search(r"line-clamp-2[^>]*>(.*?)</p>", li, re.S)
        dl = re.search(r'title="([\d,]+) downloads"', li)
        ntags = re.search(r"<span\s*>(\d+)\s*tags?</span>", li)
        ctx = re.search(r'title="Context window".*?<span[^>]*>\s*([^<]+?)\s*</span>', li, re.S)
        caps = re.findall(r"bg-indigo-50[^>]*>\s*([a-z]+)\s*</span>", li)
        sizes = re.findall(r"bg-\[#ddf4ff\][^>]*>\s*([a-z0-9.]+)\s*</span>", li)
        updated = re.search(r'title="Updated ([^"]+)"', li)
        out.append({
            "name": name,
            "description": _html.unescape(desc.group(1).strip()) if desc else "",
            "downloads": dl.group(1) if dl else "",
            "n_tags": int(ntags.group(1)) if ntags else 0,
            "ctx": ctx.group(1) if ctx else "",
            "capabilities": caps,
            "sizes": sizes,
            "updated": updated.group(1) if updated else "",
        })
    return out


def tags(name: str) -> list[dict]:
    """All tags for a model — tag, digest, size string, ctx string."""
    ns_name = name.strip().lower()
    path = ns_name if "/" in ns_name else f"library/{ns_name}"
    r = httpx.get(f"https://ollama.com/{path}/tags", timeout=TIMEOUT,
                  follow_redirects=True, headers=UA)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    html = r.text
    rows: dict[str, dict] = {}
    for m in re.finditer(rf"/{re.escape(path)}:{_TAG_LINK}", html, re.I):
        tag = m.group(1)
        if tag in rows or tag.lower() in ("null", "undefined", "none"):
            continue
        seg = html[m.end():m.end() + 2000]
        meta = _TAG_META.search(seg)
        size = meta.group(2) if meta else ""
        rows[tag] = {
            "tag": tag,
            "digest": meta.group(1) if meta else "",
            "size": size,
            "size_gb": round(_human_to_gb(size), 2) if size else 0.0,
            "size_gib": round(_human_to_gb(size) / 1.073741824, 2) if size else 0.0,
            "ctx": (meta.group(3) or "").strip() if meta else "",
        }

    def _tagkey(row):
        t = row["tag"]
        if t == "latest":
            return (0, 0, "")
        sm = re.match(r"([\d.]+)([bBmM])", t)
        size = float(sm.group(1)) * (1000 if sm.group(2).lower() == "b" else 1) if sm else 0
        return (1, -size, t)

    return sorted(rows.values(), key=_tagkey)


def model_page_meta(name: str) -> dict:
    """The model's main page: default ctx, parameter sizes, capabilities."""
    ns_name = name.strip().lower()
    path = ns_name if "/" in ns_name else f"library/{ns_name}"
    try:
        r = httpx.get(f"https://ollama.com/{path}", timeout=TIMEOUT,
                      follow_redirects=True, headers=UA)
    except httpx.HTTPError:
        return {}
    if r.status_code != 200:
        return {}
    html = r.text
    ctx = re.search(r'title="Context window".*?<span[^>]*>\s*([^<]+?)\s*</span>', html, re.S)
    caps = re.findall(r"bg-indigo-50[^>]*>\s*([a-z]+)\s*</span>", html)
    desc = re.search(r'<meta name="description" content="([^"]+)"', html)
    return {
        "ctx": ctx.group(1).strip() if ctx else "",
        "ctx_tokens": _ctx_to_tokens(ctx.group(1)) if ctx else 0,
        "capabilities": caps,
        "description": _html.unescape(desc.group(1)) if desc else "",
    }
