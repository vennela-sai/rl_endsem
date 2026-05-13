"""
Aggregate retrieval from multiple open knowledge backends for K-LLM-TOC Level 3 (Bridge).

Backends (via ``knowledge_sources``):
  - ``wikipedia`` — MediaWiki summaries
  - ``arxiv`` — arXiv Atom API (no key)
  - ``semantic_scholar`` — Semantic Scholar Graph API (no key; fair-use limits)
  - ``github`` — GitHub REST repository search (no key; strict rate limits without token)

Set ``GITHUB_TOKEN`` in the environment for higher GitHub API quotas when available.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from k_llm_toc.wiki.wikipedia_client import WikipediaConfig, build_rag_context

logger = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
SEMANTIC_SCHOLAR_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
GITHUB_SEARCH_REPOS = "https://api.github.com/search/repositories"


def _urlopen_with_retry(req: urllib.request.Request, *, timeout_s: float, retries: int = 4) -> bytes:
    """Retry on 429 / 5xx and transient network errors with exponential backoff."""
    delay = 1.25
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise


def _arxiv_search(query: str, *, max_results: int = 2, timeout_s: float = 12.0) -> list[dict[str, str]]:
    """Return short snippets from arXiv Atom API."""
    q = urllib.parse.quote(query.strip()[:200])
    url = f"{ARXIV_API}?search_query=all:{q}&start=0&max_results={max_results}"
    req = urllib.request.Request(url, headers={"User-Agent": "K-LLM-TOC/1.0 (research; +https://arxiv.org/help/api)"})
    try:
        raw = _urlopen_with_retry(req, timeout_s=timeout_s)
    except (urllib.error.URLError, TimeoutError, OSError, urllib.error.HTTPError) as e:
        logger.warning("arxiv search failed: %s", e)
        return []

    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: list[dict[str, str]] = []
    for ent in root.findall("atom:entry", ns)[:max_results]:
        title_el = ent.find("atom:title", ns)
        summ_el = ent.find("atom:summary", ns)
        title = (title_el.text or "").strip().replace("\n", " ")
        summary = (summ_el.text or "").strip().replace("\n", " ")
        if title:
            out.append(
                {
                    "title": f"[arXiv] {title}",
                    "extract": (summary[:1200] if summary else title)[:1200],
                    "source": "arxiv",
                }
            )
    return out


def _semantic_scholar_search(query: str, *, limit: int = 3, timeout_s: float = 18.0) -> list[dict[str, str]]:
    q = urllib.parse.quote(query.strip()[:280])
    fields = urllib.parse.quote("title,abstract,year")
    url = f"{SEMANTIC_SCHOLAR_SEARCH}?query={q}&limit={limit}&fields={fields}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "K-LLM-TOC/1.0 (contact: local; https://api.semanticscholar.org/)"},
    )
    try:
        raw = _urlopen_with_retry(req, timeout_s=timeout_s).decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError, urllib.error.HTTPError) as e:
        logger.warning("semantic_scholar search failed: %s", e)
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = data.get("data") or []
    out: list[dict[str, str]] = []
    for p in items[:limit]:
        title = str(p.get("title") or "").strip()
        abstract = str(p.get("abstract") or "").strip()
        year = p.get("year")
        yr = f" ({year})" if year else ""
        if not title:
            continue
        excerpt = (abstract[:1100] if abstract else title)[:1200]
        out.append(
            {
                "title": f"[Semantic Scholar]{yr} {title}".strip(),
                "extract": excerpt,
                "source": "semantic_scholar",
            }
        )
    return out


def _github_repo_search(query: str, *, per_page: int = 3, timeout_s: float = 18.0) -> list[dict[str, str]]:
    q = urllib.parse.quote(query.strip()[:240])
    url = f"{GITHUB_SEARCH_REPOS}?q={q}&sort=stars&per_page={per_page}"
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    headers = {
        "User-Agent": "K-LLM-TOC/1.0",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        raw = _urlopen_with_retry(req, timeout_s=timeout_s).decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError, urllib.error.HTTPError) as e:
        logger.warning("github search failed: %s", e)
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    items = data.get("items") or []
    out: list[dict[str, str]] = []
    for it in items[:per_page]:
        name = str(it.get("full_name") or it.get("name") or "").strip()
        desc = str(it.get("description") or "").strip()
        stars = it.get("stargazers_count")
        lang = str(it.get("language") or "").strip()
        meta_parts = []
        if stars is not None:
            meta_parts.append(f"stars={stars}")
        if lang:
            meta_parts.append(lang)
        meta = " · ".join(meta_parts)
        title = f"[GitHub] {name}" + (f" ({meta})" if meta else "")
        excerpt = (desc[:1100] if desc else name)[:1200]
        if name:
            out.append({"title": title, "extract": excerpt, "source": "github"})
    return out


def build_open_knowledge_context(
    wiki_cfg: WikipediaConfig,
    queries: list[str],
    *,
    knowledge_sources: list[str] | None = None,
) -> dict[str, Any]:
    """
    Merge configured backends into one RAG-shaped payload.

    ``articles`` entries include optional ``source`` for provenance.
    """
    ks_raw = knowledge_sources or ["wikipedia", "arxiv", "semantic_scholar", "github"]
    ks = [str(x).strip().lower() for x in ks_raw]
    articles: list[dict[str, Any]] = []
    warning: str | None = None

    if "wikipedia" in ks:
        try:
            wctx = build_rag_context(wiki_cfg, queries)
            if wctx.get("warning"):
                warning = str(wctx["warning"])
            for a in wctx.get("articles") or []:
                articles.append(
                    {
                        "title": str(a.get("title", "")),
                        "extract": str(a.get("extract", ""))[:1200],
                        "source": "wikipedia",
                    }
                )
        except Exception as e:  # noqa: BLE001
            warning = f"Wikipedia: {type(e).__name__}: {e}"
            logger.warning("%s", warning)

    if "arxiv" in ks:
        for q in queries[:3]:
            articles.extend(_arxiv_search(q, max_results=2))

    if "semantic_scholar" in ks:
        for q in queries[:3]:
            articles.extend(_semantic_scholar_search(q, limit=3))

    if "github" in ks:
        for q in queries[:2]:
            articles.extend(_github_repo_search(q, per_page=3))

    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for a in articles:
        key = (a.get("title") or "")[:120]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(a)

    order = ["wikipedia", "arxiv", "semantic_scholar", "github"]
    sources_used = [s for s in order if s in ks]

    return {
        "queries": queries,
        "articles": uniq[:16],
        "warning": warning,
        "backend": "open_knowledge",
        "sources_used": sources_used,
    }
