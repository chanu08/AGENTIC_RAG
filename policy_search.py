"""Retrieve Markdown sections with local BM25 or optional Gemini embeddings."""

import re
from collections import Counter
from dataclasses import dataclass
from math import log1p


@dataclass(frozen=True)
class Section:
    source: str
    title: str
    text: str


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class PolicyIndex:
    def __init__(self, root):
        self.sections = []
        for path in sorted((root / "Policy Documents").glob("*.md")):
            for part in re.split(r"(?m)^## ", path.read_text(encoding="utf-8-sig"))[1:]:
                title, _, body = part.partition("\n")
                self.sections.append(Section(path.name, title.strip(), body.strip()))
        if not self.sections:
            raise ValueError("No policy sections found")
        self.counts = [
            Counter(tokens(s.source + " " + s.title + " " + s.text))
            for s in self.sections
        ]
        self.df = Counter(term for c in self.counts for term in c)
        self.avg = sum(sum(c.values()) for c in self.counts) / len(self.counts)

    def search(self, query, k=3):
        terms = set(tokens(query))

        def score(i):
            c = self.counts[i]
            norm = 1.2 * (0.25 + 0.75 * sum(c.values()) / self.avg)
            return sum(
                log1p((len(self.counts) - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * c[t]
                * 2.2
                / (c[t] + norm)
                for t in terms
                if t in c
            )

        ranked = sorted(range(len(self.sections)), key=score, reverse=True)
        return [self.sections[i] for i in ranked[:k] if score(i) > 0]
