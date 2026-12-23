# Corpus

`docs.jsonl.gz`: 2,155 documentation pages, normalised by my production-rag project. Uncompressed
sha256 `39f2c331af44cb5c855ea1de2d3062bd22ae7b9149f16228683cfc083d30d7c4`.

| Pages | Repository | Commit | Licence (full text in `../licenses/`) |
|---|---|---|---|
| 430 | duckdb/duckdb-web | `6f6cd1659f0e2ddd1965b1d3f1833e7fc512e7ac` | [MIT](../licenses/duckdb-web-LICENSE.txt) |
| 1,145 | dbt-labs/docs.getdbt.com | `cd0e5b0e2b77302807f7dd126faac871e728edab` | [Apache-2.0](../licenses/dbt-docs-LICENSE.txt) |
| 580 | dagster-io/dagster | `76eed340c6b84517d91a86163c461c022ebef8d8` | [Apache-2.0](../licenses/dagster-LICENSE.txt) |

The text belongs to those projects. Changes made: front matter and page components removed, white
space normalised. `../questions.jsonl` holds the 184 questions from production-rag: 60 checked by a
person, the rest written by a model and screened.
