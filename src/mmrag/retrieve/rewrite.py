from __future__ import annotations

# Complementary query expansion. Original wording stays in the query string.
ALIASES = {
    "ai rmf": "artificial intelligence risk management framework nist ai 100-1",
    "csf": "cybersecurity framework nist cswp 29",
    "gai": "generative artificial intelligence profile nist ai 600-1",
    "generative ai profile": "nist ai 600-1 generative artificial intelligence",
    "rmf": "risk management framework",
    "cbrn": "chemical biological radiological nuclear",
    "publication number": "nist ai 100-1 nist ai 600-1 nist cswp 29",
    "mandatory": "voluntary",
}

DOC_HINTS = (
    ("generative ai profile", "nist-ai-600-1"),
    ("gai profile", "nist-ai-600-1"),
    ("cybersecurity framework", "nist-csf-2.0"),
    ("csf", "nist-csf-2.0"),
    ("ai rmf", "nist-ai-rmf-1.0"),
)


def rewrite_query(query: str) -> str:
    lowered = query.lower()
    extras = [expansion for alias, expansion in ALIASES.items() if alias in lowered]
    if not extras:
        return query
    return query + " " + " ".join(extras)


def hinted_doc(query: str) -> str | None:
    lowered = query.lower()
    for alias, doc_id in DOC_HINTS:
        if alias in lowered:
            return doc_id
    return None
