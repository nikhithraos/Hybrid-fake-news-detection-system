"""
verify.py - FREE web-based verification (no API key needed).

Idea: search the web for the pasted claim, then check
  1. Did fact-checking websites publish something saying it is false?
  2. Is it reported by trusted news outlets?
This is a heuristic (rule-based) check, not a perfect fact-checker.
"""
from urllib.parse import urlparse

try:
    from ddgs import DDGS
except ImportError:                      # older package name
    from duckduckgo_search import DDGS

TRUSTED_NEWS = [
    "thehindu.com", "indianexpress.com", "ndtv.com", "hindustantimes.com",
    "timesofindia.indiatimes.com", "livemint.com", "deccanherald.com",
    "pib.gov.in", "reuters.com", "bbc.com", "bbc.co.uk", "apnews.com",
    "aljazeera.com", "theguardian.com", "nytimes.com", "washingtonpost.com",
    "dw.com", "cnn.com", "pti.in", "indiatoday.in",
]
FACT_CHECKERS = [
    "altnews.in", "boomlive.in", "factly.in", "newschecker.in", "snopes.com",
    "factcheck.org", "politifact.com", "thequint.com", "vishvasnews.com",
    "factcrescendo.com", "fullfact.org", "reuters.com/fact-check", "apnews.com/hub/ap-fact-check",
]
FALSE_WORDS = ["fake", "false", "hoax", "misleading", "debunk", "no, ", "not true",
               "fabricated", "baseless", "misattributed", "old video", "satire", "claim is"]


def _host(url):
    return urlparse(url).netloc.lower().replace("www.", "")


def _matches(url, domains):
    u = url.lower().replace("www.", "")
    return any(d in u for d in domains)


def make_query(text, max_words=18):
    """Use the first sentence / first ~18 words as the search query."""
    first = text.strip().split("\n")[0]
    first = first.split(". ")[0]
    return " ".join(first.split()[:max_words])


def _try_search(query):
    """Try the default search engine first, then other backends. Returns (rows, last_error)."""
    last_err = None
    for kw in ({}, {"backend": "bing"}, {"backend": "brave"}, {"backend": "yahoo"}):
        try:
            with DDGS() as d:
                rows = d.text(query, max_results=10, **kw) or []
            if rows:
                return rows, None
        except Exception as e:            # rate limit / no internet / no results
            last_err = e
    return [], last_err


def search_web(query):
    """Returns a list of dicts: title, url, snippet. If everything fails, returns [{'error': ...}]."""
    results, errors = [], []
    for q in (query, query + " fact check"):
        rows, err = _try_search(q)
        if err:
            errors.append(f"{type(err).__name__}: {err}")
        for r in rows:
            results.append({"title": r.get("title", ""), "url": r.get("href") or r.get("url", ""),
                            "snippet": r.get("body", "")})
    if not results:
        return [{"error": " | ".join(errors) or "search returned no results"}]
    return results


def judge(results):
    """Pure logic: turns search results into a verdict. Easy to test."""
    if results and "error" in results[0]:
        return {"verdict": "ERROR", "reason": "Web search failed: " + results[0]["error"][:300],
                "debunked": [], "trusted": []}

    seen, debunked, trusted = set(), [], []
    for r in results:
        url = r["url"]
        if not url or url in seen:
            continue
        seen.add(url)
        blob = (r["title"] + " " + r["snippet"]).lower()
        if _matches(url, FACT_CHECKERS) and any(w in blob for w in FALSE_WORDS):
            debunked.append(r)
        elif _matches(url, TRUSTED_NEWS):
            trusted.append(r)

    trusted_hosts = {_host(r["url"]) for r in trusted}
    if debunked:
        return {"verdict": "FAKE", "reason": "Fact-checking websites have published articles labelling this claim false or misleading.",
                "debunked": debunked, "trusted": trusted}
    if len(trusted_hosts) >= 2:
        return {"verdict": "REAL", "reason": f"Reported by {len(trusted_hosts)} trusted news outlets.",
                "debunked": debunked, "trusted": trusted}
    return {"verdict": "UNVERIFIED", "reason": "Could not find enough trusted sources to confirm or deny this claim.",
            "debunked": debunked, "trusted": trusted}


def verify(text):
    return judge(search_web(make_query(text)))
