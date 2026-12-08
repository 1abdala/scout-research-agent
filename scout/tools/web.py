"""Public sources: DuckDuckGo web search and the Wikipedia API (no API keys needed)."""

from __future__ import annotations

import time

import httpx

USER_AGENT = "scout-research-agent/0.1 (LangGraph pre-task demo)"
WIKI_API = "https://en.wikipedia.org/w/api.php"


def _is_ad(url: str) -> bool:
    """Search-engine ad / click-tracking links are not citable sources."""
    return "/aclick?" in url or "duckduckgo.com/y.js" in url or len(url) > 300


def search_web(query: str, max_results: int = 4, timeout: float = 15.0) -> list[dict]:
    """Top web results as ``{title, url, text}``. Redirect/relative links are dropped."""
    from ddgs import DDGS

    raw = DDGS(timeout=int(timeout)).text(query, max_results=max_results * 2)
    if not raw:  # DuckDuckGo sometimes returns nothing on the first try; retry once
        time.sleep(1.0)
        raw = DDGS(timeout=int(timeout)).text(query, max_results=max_results * 2)
    out, seen = [], set()
    for r in raw or []:
        url = r.get("href", "")
        if not url.startswith(("http://", "https://")) or url in seen or _is_ad(url):
            continue
        seen.add(url)
        out.append({"title": r.get("title", url), "url": url, "text": r.get("body", "")[:800]})
        if len(out) == max_results:
            break
    return out


def search_wikipedia(query: str, max_pages: int = 2, timeout: float = 15.0) -> list[dict]:
    """Search Wikipedia and return the plain-text introduction of the best pages."""
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=timeout, headers=headers) as client:
        found = client.get(
            WIKI_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_pages,
                "format": "json",
            },
        )
        found.raise_for_status()
        titles = [h["title"] for h in found.json()["query"]["search"]]
        if not titles:
            return []
        pages = client.get(
            WIKI_API,
            params={
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "titles": "|".join(titles),
                "format": "json",
                "redirects": 1,
            },
        )
        pages.raise_for_status()
    by_title = {p["title"]: p for p in pages.json()["query"]["pages"].values()}
    out = []
    for t in titles:
        page = by_title.get(t)
        if page and page.get("extract"):
            out.append(
                {
                    "title": f"Wikipedia: {t}",
                    "url": "https://en.wikipedia.org/wiki/" + t.replace(" ", "_"),
                    "text": page["extract"][:1500],
                }
            )
    return out
