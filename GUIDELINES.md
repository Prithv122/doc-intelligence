# Document Intelligence Platform — 48

**Tier:** 3 (capstone) · **Python** 3.12 · `uv`, `ruff`, `pytest`

## What this is

A multi-user question-answering system over scanned and digital documents. Three claims, each tested:

1. **No user ever retrieves a passage they may not read.** Forbidden chunks are removed from the
   candidate set *before* ranking, not filtered out afterwards. The test asserts on the candidate
   set, and a deliberately broken filter must make it fail.
2. **A pinned index version keeps answering the same way** after a rebuild. Mixed versions are refused.
3. **What scanning costs is measured**, stage by stage: lost structure, misread characters, page damage.
   The protocol is in `EVAL_PLAN.md`, committed before any test number.

## Boundaries (enforced by `tests/test_boundaries.py`)

- `query_pipeline` imports only `contracts`, `acl`, `index_format`, `_vendor.rag` and itself.
- `index_pipeline` never imports `query_pipeline`. `scan` and `extraction` import neither.
- Groups come from the server-side store on every request. They are never in the token.
- There is no default-allow path: a chunk without an access entry is readable by nobody.
- `QueryResult.candidate_ids` is for audits and never leaves the server.

## Rules

- `_vendor/` is copied from my shipped repos. Fix bugs there first (see its README).
- Tests need no network, no model download and no key. Heavy packages are optional extras.
- Every number in the README comes from a file in `results/`, or is marked there as a one-off.
- OCR and local-model runs are slow: run them in the background, resumable, one at a time.
- Latency measured on a busy machine is not reported.

## Acceptance

- [x] `docintel acl audit` reports 0 leaks on the full question × user × arm × k grid; the broken-filter control is caught
- [x] Pinned queries are identical before and after a rebuild; mixed versions refused
- [x] Scan study run once on the test split; results and the null, if it is one, in the README
- [x] `docintel eval nightly` passes on the baseline and fails on a planted regression
- [x] Runs from a clean clone using only the documented steps; CI green
