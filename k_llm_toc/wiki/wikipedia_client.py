from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List

import wikipediaapi


@dataclass(frozen=True)
class WikipediaConfig:
    api_url: str = "https://en.wikipedia.org/w/api.php"
    timeout_s: float = 15.0
    user_agent: str = "K-LLM-TOC/0.1 (https://github.com/local/k-llm-toc; research)"


def load_wikipedia_config() -> WikipediaConfig:
    api_url = os.getenv("WIKIPEDIA_API_URL", "").strip() or "https://en.wikipedia.org/w/api.php"
    ua = os.getenv("WIKIPEDIA_USER_AGENT", "").strip() or WikipediaConfig.user_agent
    return WikipediaConfig(api_url=api_url, user_agent=ua)


def _wiki_client(cfg: WikipediaConfig) -> wikipediaapi.Wikipedia:
    # MediaWiki endpoint follows language code; override via proxy/env if needed (see httpx kwargs).
    return wikipediaapi.Wikipedia(user_agent=cfg.user_agent, language="en", timeout=cfg.timeout_s)


def wikipedia_search(cfg: WikipediaConfig, query: str, *, limit: int = 3) -> List[str]:
    wiki = _wiki_client(cfg)
    results = wiki.search(query)
    titles: list[str] = []
    for t in list(results.pages.keys())[: max(1, limit)]:
        titles.append(str(t))
        if len(titles) >= limit:
            break
    return titles


def wikipedia_extract(cfg: WikipediaConfig, title: str, *, chars: int = 1500) -> str:
    wiki = _wiki_client(cfg)
    page = wiki.page(title)
    if not page.exists():
        return ""
    text = page.summary or page.text or ""
    return text[:chars]


def build_rag_context(cfg: WikipediaConfig, queries: List[str]) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {
        "queries": queries,
        "articles": [],
        "warning": None,
        "backend": "wikipedia-api",
    }
    try:
        for q in queries:
            titles = wikipedia_search(cfg, q, limit=2)
            for t in titles:
                extract = wikipedia_extract(cfg, t, chars=1200)
                if extract:
                    ctx["articles"].append({"title": t, "extract": extract})
    except Exception as e:  # noqa: BLE001
        ctx["warning"] = f"Wikipedia fetch failed: {type(e).__name__}: {e}"
    return ctx
