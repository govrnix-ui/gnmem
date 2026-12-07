"""Lexical and latent retrievers over memory records (no external model downloads)."""
from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

_TOK = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or but if of to in on at for with by from is are was were be been being "
           "i you he she it we they me him her us them my your his its our their this that these "
           "those do does did have has had what when where who whom which why how so as not no".split())


def tokenize(s: str) -> list[str]:
    return [t for t in _TOK.findall(s.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.vocab = {}
        for t in self.toks:
            for w in set(t):
                self.vocab[w] = self.vocab.get(w, 0) + 1
        n = len(docs)
        self.idf = {w: np.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in self.vocab.items()}
        self.dl = np.array([len(t) for t in self.toks], float)
        self.avg = self.dl.mean() if n else 1.0
        # term-document matrix of precomputed BM25 weights (inverted-index equivalent)
        from scipy.sparse import csc_matrix
        col = {w: j for j, w in enumerate(self.vocab)}
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avg)
        rows, cols, vals = [], [], []
        for i, t in enumerate(self.toks):
            c = {}
            for w in t:
                c[w] = c.get(w, 0) + 1
            for w, f in c.items():
                rows.append(i); cols.append(col[w])
                vals.append(self.idf[w] * f * (self.k1 + 1) / (f + norm[i]))
        self.col = col
        self.W = csc_matrix((vals, (rows, cols)), shape=(n, len(col)))

    def scores(self, q: str) -> np.ndarray:
        js = [self.col[w] for w in set(tokenize(q)) if w in self.col]
        if not js:
            return np.zeros(self.W.shape[0])
        return np.asarray(self.W[:, js].sum(axis=1)).ravel()


class TFIDF:
    def __init__(self, docs: list[str]):
        self.v = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.X = self.v.fit_transform(docs)

    def scores(self, q: str) -> np.ndarray:
        return (self.X @ self.v.transform([q]).T).toarray().ravel()


class LSA:
    def __init__(self, docs: list[str], dim: int = 128, seed: int = 0):
        self.t = TFIDF(docs)
        d = min(dim, self.t.X.shape[1] - 1, self.t.X.shape[0] - 1)
        self.svd = TruncatedSVD(d, random_state=seed)
        Z = self.svd.fit_transform(self.t.X)
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    def scores(self, q: str) -> np.ndarray:
        z = self.svd.transform(self.t.v.transform([q]))
        z = z / (np.linalg.norm(z) + 1e-12)
        return (self.Z @ z.T).ravel()


class Hybrid:
    """Reciprocal-rank fusion of BM25 and LSA."""
    def __init__(self, docs: list[str], k: int = 60):
        self.a, self.l, self.k = BM25(docs), LSA(docs), k

    def scores(self, q: str) -> np.ndarray:
        out = np.zeros(len(self.a.toks))
        for s in (self.a.scores(q), self.l.scores(q)):
            r = np.empty(len(s)); r[np.argsort(-s, kind="stable")] = np.arange(len(s))
            out += 1.0 / (self.k + r + 1)
        return out
