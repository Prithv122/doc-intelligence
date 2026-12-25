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
| Licence | MIT (DuckDB) and Apache-2.0 (dbt, Dagster), texts in [`data/licenses/`](data/licenses) |
| Questions | 184, of which 178 have labelled evidence; 134 are in the scan study, 44 of those checked by a person |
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

The two halves never import each other, and a test enforces it. They share the index format and the search
primitives in `_vendor/rag`.

## 4. Key decisions and tradeoffs

| Decision | Chose | Over | Why |
|---|---|---|---|
| Where access is enforced | Before ranking, on the candidate set | Filtering the results | Filtering late returns short lists (table below), and hidden text has already shaped the order |
| Word rarity in BM25 | Counted over the chunks this user may read, per query | Counted once over everything | Shared counts leak: the order of two permitted passages showed how many hidden chunks held a word |
| Withdrawing a document | One live file that narrows every version | Rules stored with each version | A caller who pinned an old version would have kept reading it |
| A missing or broken restrictions file | Refuse every query | Treat it as "no restrictions" | A lost file must not hand documents back |
| Nightly index versions | Built beside the live one, promoted on a pass | Replaced in place | A build that fails the check never serves a question |
| Scoring scanned pages | Match lines to the source by position on the page | Match recognised text to the answer | Bad OCR would remove a question from the test instead of failing it |
| OCR runtime | ONNX Runtime | Paddle's own CPU kernels | About 10 CPU-seconds a page against 63 or more, for 11.6 % against 11.3 % character error. One page on one busy machine, so a rough guide |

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
text and requires identical results, order and scores. Keyword scoring drops hidden passages before it looks a
word up, so its running time does not depend on how many of them hold it. I have not measured the timing of whole
requests. Recall is over the evidence each user may read.

### The nightly check

I planted a fault to test it: a copy of the real index with its embeddings shuffled. The first version of the
check let it through, because keyword search carries the combined score (recall@5 0.708 to 0.697). Each search
mode now has its own gate. The faulty copy is refused, with embedding search down from 0.556 to 0, and a clean
rebuild passes with no change. That was a one-off test, written up in [`NOTES.md`](NOTES.md) and not kept as a
results file.

The job runs in Dagster at 02:00 UTC while this is open. On 25 December 2026 I left it to start by itself, with the
clock set to 02:00 India time: 0 leaks in 8,544 checks, no change in recall, and the new version went live after 9.4
minutes. Nothing in the documents had changed, so that night shows the job runs, not how long new text takes.

```bash
uv sync --all-groups --extra ui --extra embed --extra orchestrate
uv run dagster dev -m docintel.orchestrate.definitions
```

It embeds only text the live version does not already hold. Build the real index first: starting from a `hash`
index, the first run embeds everything. If you withdraw a document, questions about it are left out of the check.

### What scanning costs

The protocol, the four hypotheses and the damage levels were [fixed in a commit](EVAL_PLAN.md) before anything
was scored here. The clean-text score was not a surprise: `production-rag` had already chosen this hybrid search
and published its recall on all 184 questions, which include these 134. The scan results were new.

<!-- generated:hypotheses:start -->
| Id | Estimate | 95 % interval | Supported | Rule |
|---|---|---|---|---|
| H1 | +0.276 | [+0.189, +0.368] | yes | recall@5 markdown - ocr_s2: interval excludes 0 and estimate >= 0.05 |
| H2 | +0.015 | [-0.047, +0.071] | no | (markdown - textlayer) - (textlayer - ocr_s0) > 0, interval excludes 0 |
| H3 | +0.067 | [-0.023, +0.158] | no | (bm25 drop) - (dense drop), textlayer to ocr_s2, > 0, interval excludes 0 |
| H4 | +0.093 | [-0.723, +0.430] | no | relative F1 drop - relative recall@5 drop, markdown to ocr_s2, > 0, interval excludes 0 (independent bootstraps) |
<!-- generated:hypotheses:end -->

<!-- generated:scan:start -->
| Condition | Arm | Questions | recall@5 | recall@10 | nDCG@10 | Unreachable |
|---|---|---|---|---|---|---|
| markdown | bm25 | 134 | 0.724 [0.641, 0.799] | 0.776 [0.695, 0.847] | 0.652 [0.576, 0.722] | 1 |
| markdown | dense | 134 | 0.575 [0.484, 0.662] | 0.657 [0.569, 0.735] | 0.513 [0.434, 0.589] | 1 |
| markdown | hybrid_score_weighted | 134 | 0.739 [0.656, 0.813] | 0.791 [0.710, 0.863] | 0.683 [0.604, 0.756] | 1 |
| textlayer | bm25 | 134 | 0.701 [0.619, 0.778] | 0.754 [0.664, 0.833] | 0.605 [0.524, 0.680] | 0 |
| textlayer | dense | 134 | 0.463 [0.380, 0.549] | 0.567 [0.489, 0.645] | 0.367 [0.304, 0.432] | 0 |
| textlayer | hybrid_score_weighted | 134 | 0.709 [0.621, 0.790] | 0.784 [0.699, 0.858] | 0.604 [0.524, 0.677] | 0 |
| ocr_s0 | bm25 | 134 | 0.679 [0.592, 0.761] | 0.731 [0.640, 0.813] | 0.596 [0.514, 0.674] | 0 |
| ocr_s0 | dense | 134 | 0.425 [0.338, 0.515] | 0.530 [0.442, 0.616] | 0.350 [0.282, 0.421] | 0 |
| ocr_s0 | hybrid_score_weighted | 134 | 0.694 [0.603, 0.778] | 0.761 [0.674, 0.838] | 0.595 [0.514, 0.670] | 0 |
| ocr_s1 | bm25 | 134 | 0.687 [0.600, 0.767] | 0.731 [0.640, 0.813] | 0.600 [0.516, 0.678] | 0 |
| ocr_s1 | dense | 134 | 0.425 [0.338, 0.515] | 0.537 [0.451, 0.621] | 0.359 [0.290, 0.429] | 0 |
| ocr_s1 | hybrid_score_weighted | 134 | 0.687 [0.595, 0.770] | 0.769 [0.684, 0.843] | 0.593 [0.514, 0.667] | 0 |
| ocr_s2 | bm25 | 134 | 0.493 [0.401, 0.580] | 0.530 [0.437, 0.617] | 0.401 [0.319, 0.480] | 0 |
| ocr_s2 | dense | 134 | 0.321 [0.234, 0.414] | 0.381 [0.289, 0.474] | 0.255 [0.189, 0.325] | 0 |
| ocr_s2 | hybrid_score_weighted | 134 | 0.463 [0.366, 0.556] | 0.575 [0.478, 0.664] | 0.420 [0.337, 0.500] | 0 |
| ocr_s3 | bm25 | 134 | 0.187 [0.114, 0.265] | 0.269 [0.192, 0.351] | 0.173 [0.114, 0.239] | 0 |
| ocr_s3 | dense | 134 | 0.194 [0.126, 0.268] | 0.254 [0.178, 0.333] | 0.149 [0.101, 0.203] | 0 |
| ocr_s3 | hybrid_score_weighted | 134 | 0.239 [0.167, 0.315] | 0.328 [0.238, 0.421] | 0.198 [0.138, 0.264] | 0 |
<!-- generated:scan:end -->

What this shows, for the hybrid search the app uses:

- **Clean and lightly damaged scans cost about 5 points, with wide intervals.** Recall@5 went from 0.739 on the
  original files to 0.694 on clean scans (drop 0.045, 95 % interval 0.000 to 0.098) and 0.687 on light damage
  (0.052, 0.006 to 0.107). The clean-scan drop could be nothing.
- **It falls sharply after that.** At medium damage, with a median of 8 % of characters wrong, it was 0.463; at
  heavy damage, 0.239. At medium damage 39 of the 134 questions got worse and 2 got better.
- **Most of the loss is misread characters.** The same pages with perfect characters scored 0.709, so losing
  the markup explains 0.030 of the 0.276 drop.
- **Two of my three retrieval guesses failed.** I expected lost structure to cost more than misreading on a clean
  scan, and lexical search to suffer more than dense search. Neither difference could be told from zero.

In practice: measure the character error of an archive before trusting search over it. Around 1 to 2 % overall
cost little here, and around 10 % cost a lot. I did not test between them.

### Extraction

<!-- generated:extraction:start -->
| Condition | Documents | Micro F1 |
|---|---|---|
| markdown | 45 | 0.681 [0.383, 0.857] |
| ocr_s2 | 45 | 0.364 [0.175, 0.621] |
<!-- generated:extraction:end -->

**This part is inconclusive.** I expected extraction to lose more than retrieval, and 45 sections are too few to
tell. One section holds 14 of the 51 labelled settings; the model read it perfectly from the original and failed
on the scan. Leaving it out, which I tried after seeing the result, F1 goes from 0.540 to 0.462 and extraction
loses less than retrieval, not more. The model also failed on 12 of the 45 original sections, mostly by not
quoting the text exactly, and on 8 of the scans. A failed section counts as nothing found.

One result needs no interval: of the 17 quotes the model gave from scans, none matches the true page text. It
copied misread characters faithfully (`defaut_colation`), so check a quote against the page image, not the OCR.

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

The real index and the OCR step need PyTorch and ONNX Runtime, which have no builds for Intel Macs at the locked
versions. The quick version runs without them.

**The app, quick version.** `hash` replaces the embedding model with a stand-in, so it starts in minutes and
finds worse passages.

```bash
cp .env.example .env     # set DOCINTEL_JWT_SECRET_KEY to 32 or more random characters
uv run docintel index build --embedder hash
uv run docintel users seed     # asks for one password (12 characters or more) for ada, bruno, carla, dmitri, eve, frank
uv run docintel serve
```

In a second terminal: `uv run streamlit run app/streamlit_app.py`. Sign in as `ada`, who reads everything,
then as `eve`, who reads public pages only, and ask the same question. A question asked while the API is still
starting waits for it.

**The real index.** `uv sync --all-groups --extra ui --extra embed`, then `uv run docintel index build
--version v2`. This downloads the embedding model, embeds 22,789 chunks and takes hours without a GPU. It goes live
at once; add `--no-current` to check it first with `docintel eval nightly --version v2 --promote`.

**With Docker.** Build an index as above, set the key in `.env`, then `docker compose up`. The first lines of
`docker-compose.yml` show how to add the demo users. The web app starts once the API has
loaded the index and its embedding model. The first start also downloads that model, unless the index was built
with `--embedder hash`.

**The study.** The recovered text and the model's replies are committed, so neither OCR nor Ollama is needed:

```bash
uv sync --all-groups --extra ui --extra embed
uv run docintel study score --reuse index/v2 --reason "reproduction"
uv run docintel extract run --replay
uv run docintel extract score
uv run docintel report --check
```

`--reuse` takes the vectors of unchanged pages from the real index. The test questions were meant to be scored
once, so a repeat needs `--reason`, and `results/test_runs.jsonl` records it. To redo the OCR as well, add `--extra
ocr` and start with `docintel scan run --split test`.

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
