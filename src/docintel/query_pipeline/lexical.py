"""BM25 over the rows one asker may read, as if no other chunk existed."""

from __future__ import annotations

import numpy as np

from docintel._vendor.rag.bm25 import BM25Index, tokenize


def lexical_scores(index: BM25Index, question: str, eligible: np.ndarray) -> np.ndarray:
    """One score per row of the index, zero outside `eligible`.

    `index` holds term weights without IDF. N and each term's document frequency are
    counted over the eligible rows, so no other row can change a score.
    """
    total = np.zeros(len(index.chunk_ids))
    columns = [index.vocabulary[t] for t in tokenize(question) if t in index.vocabulary]
    if not columns or not eligible.size:
        return total
    found = index.weights[:, columns].tocsr()[eligible]
    df = found.getnnz(axis=0)
    idf = np.log(1.0 + (eligible.size - df + 0.5) / (df + 0.5))
    total[eligible] = found @ idf
    return total
