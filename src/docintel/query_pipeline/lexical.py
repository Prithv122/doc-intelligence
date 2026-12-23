"""BM25 over the rows one asker may read, as if no other chunk existed."""

from __future__ import annotations

import numpy as np

from docintel._vendor.rag.bm25 import BM25Index, tokenize


def lexical_scores(index: BM25Index, question: str, eligible: np.ndarray) -> np.ndarray:
    """One score per row of the index, zero outside `eligible`.

    `index` holds term weights without IDF. N and each term's document frequency are
    counted over the eligible rows, so no other row can change a score.

    The rows are cut first, whatever the words are. Looking words up over every row would take
    longer the more hidden chunks hold them, which someone could time.
    """
    total = np.zeros(len(index.chunk_ids))
    if not eligible.size:
        return total
    rows = index.weights.tocsr()[eligible]
    # An unknown word reads an added empty column, so it costs what a hidden word costs.
    empty = rows.shape[1]
    rows.resize(rows.shape[0], empty + 1)
    terms = [index.vocabulary.get(t, empty) for t in tokenize(question)]
    found = rows[:, np.array(terms, dtype=np.intp)]
    found.sort_indices()
    df = found.getnnz(axis=0)
    idf = np.log(1.0 + (eligible.size - df + 0.5) / (df + 0.5))
    total[eligible] = found @ idf
    return total
