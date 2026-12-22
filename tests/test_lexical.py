"""Lexical scores come only from the rows the asker may read."""

import json
import math

import pytest

from docintel import index_format
from docintel._vendor.rag.bm25 import K1, B, tokenize
from docintel.contracts import ChunkACL, Document, Principal
from docintel.fixtures import HashEmbedder
from docintel.index_pipeline import build_index
from docintel.query_pipeline import IndexQueryService

ARMS = ("bm25", "dense", "hybrid", "hybrid_score_weighted")
AVGDL = 80.0
Q = "merger merger parquet alpha secretword"
VISIBLE = [
    "merger alpha one two",
    "parquet alpha one two three four",
    "parquet merger export and a few more words here",
    "alpha only",
]
READER = Principal("r", frozenset({"public"}))
EVERYTHING = Principal("r", frozenset({"public", "finance"}))


def doc(tool, i, text):
    name = f"{tool}/{i:02}"
    return Document(name, tool, f"{i}.md", name, f"https://example.org/{name}", text)


def rules(chunks):
    group = {"open": "public", "closed": "finance"}
    return {c.chunk_id: ChunkACL(c.chunk_id, frozenset({group[c.tool]})) for c in chunks}


def service(path, hidden):
    docs = [doc("open", i, t) for i, t in enumerate(VISIBLE)]
    docs += [doc("closed", i, t) for i, t in enumerate(hidden)]
    build_index(docs, rules, HashEmbedder(), "v1", path, embed_version="1")
    return IndexQueryService(path, lambda m: HashEmbedder(m.embed_dim))


def seen(svc, principal, arm):
    result = svc.query(Q, principal, arm=arm, k=10)
    return json.dumps([(h.chunk_id, repr(h.score)) for h in result.hits]).encode()


@pytest.mark.parametrize("arm", ARMS)
def test_forbidden_text_does_not_move_a_single_score(tmp_path, arm):
    few = service(tmp_path / "few", ["filler words"])
    many = service(tmp_path / "many", ["merger secretword " * 40] * 15)
    assert seen(few, READER, arm) == seen(many, READER, arm)


def test_a_reader_of_everything_gets_bm25_with_the_fixed_length(tmp_path):
    svc = service(tmp_path, ["merger secretword " * 40, "parquet " * 3, "nothing shared"])
    chunks = index_format.load_index(tmp_path, "v1").chunks
    texts = {c.chunk_id: tokenize(c.text) for c in chunks}
    expected = {}
    for cid, tokens in texts.items():
        score = 0.0
        for term in tokenize(Q):
            f = tokens.count(term)
            df = sum(term in other for other in texts.values())
            if f:
                idf = math.log(1.0 + (len(texts) - df + 0.5) / (df + 0.5))
                score += idf * f * (K1 + 1) / (f + K1 * (1 - B + B * len(tokens) / AVGDL))
        if score:
            expected[cid] = score
    hits = svc.query(Q, EVERYTHING, arm="bm25", k=10).hits
    assert {h.chunk_id: h.score for h in hits} == pytest.approx(expected, rel=1e-6)


def test_an_index_of_the_old_format_is_refused(tmp_path):
    svc = service(tmp_path, [])
    path = tmp_path / "v1" / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("format", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(index_format.IndexFormatError, match=r"format 1.*index build"):
        svc.query(Q, READER, pin="v1")
    with pytest.raises(index_format.IndexFormatError, match="format 1"):
        index_format.set_current(tmp_path, "v1")
