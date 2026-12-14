"""Shared test helpers: a tiny offline embedder and a fake LLM, so the tests need no
model downloads and no API key."""
import hashlib
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DIM = 256
STOP = set("the a an of to in is are does do what how many who which for and or be by on at as it its this that with from".split())


class HashEmbedder:
    """Bag-of-words hashing embedder: texts that share words get similar vectors."""

    def encode(self, texts):
        out = []
        for t in texts:
            v = [0.0] * DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if w in STOP:
                    continue
                w = w.rstrip("s")  # crude stemming: semesters -> semester
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


class FakeLLM:
    """Records what it was given and returns the first retrieved chunk."""

    def __init__(self):
        self.calls = []

    def generate(self, question, chunks):
        self.calls.append((question, chunks))
        return chunks[0]
