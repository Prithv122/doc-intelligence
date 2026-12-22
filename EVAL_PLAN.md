# Evaluation plan

Written before any test number exists. **Status: FROZEN 2026-12-22**, with the damage levels in §3 fixed
on the development pages. Changes after that are dated amendments, never edits.

## 1. Questions

**Primary.** How much does retrieval lose when a document arrives as a scan instead of text, and which
stage loses it: the missing structure, the misread characters, or the page damage?

**Secondary.** How much does structured extraction lose on the same path?

**Invariants (pass or fail, not questions).** Zero forbidden chunks in any candidate set. A pinned
version returns the same ranking after a rebuild.

## 2. Data and splits

- Index: all 2,155 documents of the pinned DuckDB, dbt and Dagster docs (MIT / Apache-2.0) from my
  production-rag project, with its 184 questions.
- **Scan set:** every evidence document of at most 16,000 characters, except the development document:
  79 documents. **Test questions:** the 134 answerable questions whose evidence lies wholly inside it
  (44 checked by a person, the rest model-written and screened).
- In each condition all 79 documents are replaced together by their recovered text. The other 2,076
  stay clean. So gold passages are damaged while their competitors are not, which is the harder case
  and is what a mixed archive looks like.
- **Development:** `duckdb/sql/statements/export` plus 9 non-evidence documents drawn with seed 48.
  Damage levels, line joining and every threshold are set on these only.
- **Extraction:** the 80 sections and `duckdb_settings()` oracle from structured-extract, scored on the
  45 hand-labelled ones.

## 3. Conditions

| Condition | What the system receives |
|---|---|
| `markdown` | the original file |
| `textlayer` | the rendered page's exact characters, no markup: a born-digital PDF |
| `ocr_s0` | PP-OCRv5 mobile (ONNX Runtime) on the undamaged page image |
| `ocr_s1`, `ocr_s2`, `ocr_s3` | the same after light, medium and heavy damage (rotation, downscale, blur, noise, JPEG) |

`textlayer` and all `ocr_*` conditions use the same line-to-paragraph code, so they differ only in
characters. The packing rules and the 1,200-character limit are the same everywhere. Recovered text has
no markup, so none is looked for in it: a page line reading `# values.yaml` is a comment, not a heading.

Damage levels, chosen on the ten development documents so that median character error rises from s0 to
s3 with s2 a poor but usable scan (target 5 to 15 %):

| Level | Rotation | Scale | Blur | Noise | JPEG quality | Median character error, development |
|---|---|---|---|---|---|---|
| s0 | 0 | 1 | 0 | 0 | none | 0.6 % |
| s1 | 0.4° | 0.7 | 0.5 | 8 | 60 | 1.4 % |
| s2 | 0.8° | 0.5 | 0.7 | 16 | 40 | 8.6 % |
| s3 | 1.0° | 0.45 | 0.7 | 18 | 30 | 22.3 % |

Two heavier settings for s3 were tried and dropped: about half of the characters came back wrong, or more.

**Gold passages.** Each rendered line keeps the source character span it came from. A recognised line
gets its span from page position. A chunk's span is the union of its lines' spans, and the same
overlap rule (at least half of the evidence, else the best-overlapping chunk) applies in every
condition. The recognised text is never matched against the answer, so garbling cannot remove a
question from scoring. If no chunk overlaps the evidence, the question scores 0;
if some evidence passages have no overlapping chunk, they stay in the denominator as misses.

**What the baseline is.** `markdown` uses the chunks production-rag ships, unchanged. That index keeps a
section's heading beside the chunk and does not search it, so 579 of the 674 headings in these documents
are not searchable there, while on a page a heading is ordinary text and is. One question (q0064) has a
heading as its evidence and scores 0 in `markdown` by the rule above. Both effects make scans look
better, so they work against H1 and H2. Recovered chunks are also about 55 % longer, because nothing
marks where a section ends. All of this is part of what losing the structure does.

## 4. Measures

- Character error rate and word error rate against `textlayer`.
- **Primary: recall@5 for `hybrid_score_weighted`**, the arm production-rag selected. Also recall@10,
  nDCG@10, and the `bm25` and `dense` arms.
- Extraction: F1 of setting names (micro, over documents), and the share of quoted evidence that also
  appears in the source.
- Intervals: 95 % paired bootstrap, 10,000 draws, seed 48, resampling **documents** (questions sharing
  a document move together).

## 5. Hypotheses

| | Claim | Supported if |
|---|---|---|
| H1 | Medium damage costs retrieval | recall@5 `markdown` − `ocr_s2`: interval excludes 0 **and** the point estimate is at least 0.05 |
| H2 | Lost structure costs more, net of headings becoming searchable, than misread characters on a clean scan | (`markdown` − `textlayer`) − (`textlayer` − `ocr_s0`) > 0, interval excludes 0 |
| H3 | Lexical search suffers more from misread characters than dense search | (`bm25` drop) − (`dense` drop) from `textlayer` to `ocr_s2` > 0, interval excludes 0 |
| H4 | Extraction loses more than retrieval | relative F1 drop − relative recall@5 drop, `markdown` to `ocr_s2`, > 0, interval excludes 0 (independent bootstraps) |

Anything else is exploratory and labelled so. "No measurable loss" is a result. The test split is
scored once; the command refuses a second run unless told why, and the reason is recorded.

## 6. Access control audit

Synthetic, and stated as such: the documents are public, so 6 users, 4 groups and the rules are
generated with a seed. Documents are restricted by tool; about 10 % of chunks carry a stricter rule.

- Grid: 184 questions × 6 users × 4 arms (`bm25`, `dense`, `hybrid`, `hybrid_score_weighted`) × k 5 and 10.
- **Pass: 0 forbidden chunks in `candidate_ids`, and 0 in the results.** Control: a filter with one
  planted hole must be reported as a failure.
- Cost of doing it right: recall@10 over permitted gold, filtering before ranking against filtering
  after, and how often filtering afterwards returns fewer than k.
- **Pass: what a user cannot read cannot change what they see.** Two indexes that differ only in
  forbidden chunks must give the same user the same ids, order and scores in every arm. So BM25's word
  rarity is computed over the chunks the user may read, and its average length is a constant (80 tokens),
  here and in the scan study.

## 7. Known limits

One corpus, technical English, synthetic damage on rendered pages (no photographs or handwriting), one
OCR engine, most questions model-written. Extraction uses one local 7B model, with a 12,288-token window: a
first answer too long to send back for repair counts as a failed extraction, not as an outage.
