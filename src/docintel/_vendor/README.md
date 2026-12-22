# Vendored code

Copied from my own shipped repositories (all MIT) so this repo runs on its own. Pinned:

| Folder | Repository | Commit | Changes made here |
|---|---|---|---|
| `rag/` | production-rag | `0af3b59` | `Document` imported from `docintel.contracts`; tracing calls removed from `generate.py`; `groundtruth.py` cut to the label loader and gold-chunk rule |
| `extract/` | structured-extract | `9bdcfa4` | absolute imports made relative; `score.py` cut to the scoring rules, file loading removed |
| `obs/` | observable-api | `ea12480` | rate limiter removed. It trusts any `X-Request-ID` and logs `X-API-Key`, so `api/guard.py` sits outside it and cleans both |
| `auth/` | fastapi-service | `0dc4353` | settings import only |

Fix a bug in the source repository first, then re-copy.
