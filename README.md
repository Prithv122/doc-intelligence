# doc-intelligence

> Question answering over scanned and digital documents for many users, where a passage you may not
> read cannot reach you, or change what does.

[![CI](https://github.com/Prithv122/doc-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Prithv122/doc-intelligence/actions/workflows/ci.yml)

**Live demo:** not deployed, runs locally (see section 6)
**Stack:** Python 3.12 · FastAPI · Streamlit · PP-OCRv5 on ONNX Runtime · own BM25 + bge-small · Dagster · Ollama · Docker

---

## 1. The problem

A company wants one search box over its documents. Two things usually go wrong, and neither shows in a demo:

- **Access.** Search finds a file the person may not open. The common fix, dropping it from the results
  afterwards, leaves short lists and lets hidden text steer the ranking.
- **Scans.** Part of the archive is paper. Retrieval is tested on clean text, then pointed at OCR output.

This system enforces the first and measures the second.

## 2. The data

| | |
|---|---|
| Documents | 2,155 pages of DuckDB, dbt and Dagster documentation, from [production-rag](https://github.com/Prithv122/production-rag) |
| Licence | MIT (DuckDB) and Apache-2.0 (dbt, Dagster) |
| Questions | 184 with labelled evidence; 134 are in the scan study, 44 of those checked by a person |
| Extraction labels | 45 hand-labelled sections from [structured-extract](https://github.com/Prithv122/structured-extract) |
| Refresh | One-off, pinned by commit |

**Synthetic parts.** The documents are public, so the 6 users, 4 groups and access rules are generated from
a seed. The scans are rendered pages with simulated damage, not photographs.

## 3. Architecture

```mermaid
flowchart LR
    subgraph Build
        P[Page images] --> O[OCR] --> A[Match lines to source] --> C[Chunks]
        M[Markdown] --> C
        C --> V[(Index v1, v2, ...)]
        N[Nightly check] -->|goes live only on a pass| V
    end
    subgraph Ask
        U[User] --> W[Web app] --> API[API: who is this?]
        API --> K[Chunks this user may read]
        V --> K
        X[Live restrictions] --> K
        K --> R[Rank] --> Q[Passages, optional answer]
        Q -->|access read again| W
    end
```

The two halves share a file format and no code: `query_pipeline` may not import `index_pipeline`, and a
test enforces it.

## 4. Key decisions and tradeoffs

| Decision | Chose | Over | Why |
|---|---|---|---|
| Where access is enforced | Before ranking, on the candidate set | Filtering the results | Filtering late returns short lists (table below), and hidden text has already shaped the order |
| Word rarity in BM25 | Counted over the chunks this user may read, per query | Counted once over everything | Shared counts leak: the order of two permitted passages showed how many hidden chunks held a word |
| Withdrawing a document | One live file that narrows every version | Rules stored with each version | A caller who pinned an old version would have kept reading it |
| A missing or broken restrictions file | Refuse every query | Treat it as "no restrictions" | A lost file must not hand documents back |
| New index versions | Built beside the live one, promoted on a pass | Replaced in place | A bad build never serves a question |
| Scoring scanned pages | Match lines to the source by position on the page | Match recognised text to the answer | Bad OCR would remove a question from the test instead of failing it |
| OCR runtime | ONNX Runtime | Paddle's own CPU kernels | About 10 CPU-seconds a page against 63 or more, for 11.6 % against 11.3 % character error on the same page |

## 5. Results

Every table here is written by `docintel report` from files in `results/`, and CI fails if they differ.

### Access

<!-- generated:acl_audit:start -->
| Check | Result |
|---|---|
| Queries checked | 8,832 |
| Forbidden chunks in a candidate set | 0 |
| Forbidden chunks in a result | 0 |
| Planted hole in the filter caught | yes |
| recall@10, filter before ranking | 0.792 |
| recall@10, filter afterwards | 0.773 |
| Fewer than 10 results only because of filtering afterwards | 256 of 480 user and question pairs |
<!-- generated:acl_audit:end -->

Every question was asked as every user, in four search modes and at two depths. The control is a filter with
one planted hole, which the audit has to catch. A separate test builds two indexes that differ only in hidden
text and requires identical results, order and scores. Recall is over the evidence each user may read.

### What scanning costs

The protocol, the four hypotheses and the damage levels were [fixed in a commit](EVAL_PLAN.md) before any
test score existed.

<!-- generated:hypotheses:start -->
<!-- generated:hypotheses:end -->

<!-- generated:scan:start -->
<!-- generated:scan:end -->

### Extraction

<!-- generated:extraction:start -->
<!-- generated:extraction:end -->

### Limits

One corpus of technical English, simulated damage, one OCR engine, mostly model-written questions, one local
7B model for extraction. No response times are given: the machine was busy, so they would mean nothing.

## 6. How to run

Needs [uv](https://docs.astral.sh/uv/). The tests need no key, model or network.

```bash
git clone https://github.com/Prithv122/doc-intelligence.git
cd doc-intelligence
uv sync --all-groups --extra ui
uv run pytest
uv run docintel acl audit --fixture
```

**The app, quick version.** `hash` replaces the embedding model with a stand-in, so it starts in minutes and
finds worse passages.

```bash
cp .env.example .env     # set DOCINTEL_JWT_SECRET_KEY to 32 or more random characters
uv run docintel index build --embedder hash
uv run docintel users seed     # asks for one password shared by ada, bruno, carla, dmitri, eve and frank
uv run docintel serve
```

In a second terminal: `uv run streamlit run app/streamlit_app.py`. Sign in as `ada`, who reads everything,
then as `eve`, who reads public pages only, and ask the same question.

**The real index.** `uv sync --all-groups --extra ui --extra embed`, then `uv run docintel index build
--version v2`. This embeds 22,789 chunks and is slow without a GPU.

**With Docker.** Build an index as above, set the key in `.env`, then `docker compose up`. The first lines of
`docker-compose.yml` show how to add the demo users.

**The study.** `uv sync --all-groups --extra embed --extra ocr`, then `docintel scan run --split test` and
`docintel study score`. The recovered text is committed in `data/scan/`, so the OCR step can be skipped. The
test questions may be scored once: a second run needs `--reason`, and `results/test_runs.jsonl` keeps the
record.

## 7. What I'd change at 100× scale

- **Access checks** compare every chunk with the user in Python on each query. At 2 million chunks that is the
  first thing to break. I would store one bitmap per group and combine them.
- **Per-user word counts** need the query's columns for the readable rows. A search engine cannot do that
  cheaply, so I would keep counts per group and accept a small, stated leak between groups.
- **The index is loaded into memory** by each API process. It would move to a vector store with filtering
  inside the search, and the audit would then have to test that filter.
- **Users and restrictions are files with a lock.** They would become database tables.
- **OCR runs one process per core.** It would become a queue with GPU workers.

---

## References

- PP-OCRv5, [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) (Apache-2.0)
- [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT)
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009)
- [DejaVu fonts](https://dejavu-fonts.github.io/), for the rendered pages (`assets/LICENSE_DEJAVU`)
- Code copied from my own repositories is listed in `src/docintel/_vendor/README.md`
