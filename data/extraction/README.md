# Extraction inputs

Copied from my `structured-extract` repository at commit `9bdcfa4`. Nothing here is edited
apart from the two selections noted below.

| File | From | Contents |
|---|---|---|
| `documents/*.md` | `data/corpus/documents/` | 80 of the 120 sections: the 45 hand-labelled ones and the 35 rows of the reference table |
| `corpus.jsonl` | `data/corpus/corpus.jsonl` | the manifest lines for those 80, unchanged |
| `recall_labels.jsonl` | `data/labels/` | which settings each of the 45 sections documents, labelled by hand |
| `settings.jsonl` | `data/oracle/` | `duckdb_settings()` from DuckDB v1.5.5: names, types, scopes, aliases |
| `docs_reference.jsonl` | `data/oracle/` | the documented defaults from the configuration reference table |

The manifest's `sha256` is taken over a document's text without its trailing newline, and is
checked on every load.

## Licence

The documents and the reference table are excerpts of the DuckDB documentation,
[`duckdb/duckdb-web`](https://github.com/duckdb/duckdb-web) at
`6f6cd1659f0e2ddd1965b1d3f1833e7fc512e7ac`, MIT, Copyright 2018-2025 Stichting DuckDB
Foundation. `settings.jsonl` comes from DuckDB, also MIT. The labels are mine, under the MIT
licence of `structured-extract`.

The MIT permission notice that applies to the DuckDB material:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify, merge,
> publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
> to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
> PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
> FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.
