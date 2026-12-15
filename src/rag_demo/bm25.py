"""BM25 keyword scoring and Reciprocal Rank Fusion, used for hybrid retrieval.

Vector search finds text with a similar meaning but can miss exact terms such as a figure, a
name or a defined term. BM25 matches those exactly. Both rankings are merged with RRF.
"""

import math
import re
from collections import Counter

K1 = 1.5
B = 0.75
RRF_K = 60  # the constant from the original RRF paper

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# Phrases that every question of the benchmark repeats. They say nothing about where the answer is.
BOILERPLATE = re.compile(
    r"(if (there is|data is|the data is|information is)[^.?]*?(return|state|answer)[^.?]*[.?]?)"
    r"|(according to the annual report)|(in the annual report)|(at the end of the period[^.?]*)",
    re.IGNORECASE,
)
STOPWORDS = frozenset(
    "did does do what was is the of for in a an to and or any by as at on with from that this "
    "value total number mention mentioned announce announced detail outline annual report latest "
    "filing period listed return false true n a if there no".split()
)


def keyword_query(question: str, company_names: tuple[str, ...] = ()) -> str:
    """The words of a question worth matching exactly.

    The company name appears on almost every page of its own report and the question template
    is the same for all questions, so both only add noise to a BM25 query.
    """
    text = BOILERPLATE.sub(" ", question)
    for name in sorted(company_names, key=len, reverse=True):
        text = re.sub(re.escape(name), " ", text, flags=re.IGNORECASE)
    return " ".join(t for t in tokenize(text) if t not in STOPWORDS)


class BM25:
    """Okapi BM25 over a fixed list of documents (here: the chunks of one report)."""

    def __init__(self, documents: list[str]):
        self.term_counts = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.term_counts]
        self.avg_length = (sum(self.lengths) / len(documents)) if documents else 0.0
        doc_freq: Counter[str] = Counter()
        for counts in self.term_counts:
            doc_freq.update(counts.keys())
        n = len(documents)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        """(document index, score) of the k best documents, best first. Zero scores are dropped."""
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        scored = []
        for i, counts in enumerate(self.term_counts):
            norm = K1 * (1 - B + B * self.lengths[i] / self.avg_length)
            score = sum(
                self.idf[t] * counts[t] * (K1 + 1) / (counts[t] + norm)
                for t in terms
                if t in counts
            )
            if score > 0:
                scored.append((i, score))
        return sorted(scored, key=lambda s: s[1], reverse=True)[:k]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge ranked id lists: score(id) = sum of 1 / (k + rank). Best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda s: s[1], reverse=True)
