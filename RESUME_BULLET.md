# Resume Bullets: document intelligence platform

Form: **action → technical specifics → measured outcome.** Every number is in `results/`. The users and access
rules are synthetic and the scans are simulated damage; say so if asked.

---

## Bullets

- **AI engineer angle.** Built a multi-user retrieval platform over 2,155 technical documents (FastAPI,
  Streamlit, own BM25 + bge-small hybrid search) that applies access rules before ranking. An automated audit
  found 0 forbidden passages in 8,832 checks (synthetic users and rules; every user, question, search mode and depth) and caught a
  deliberately broken filter; filtering early also raised recall@10 from 0.773 to 0.792.
- **Data science angle.** Pre-registered and ran, once, a study of what scanning costs search: 134 questions,
  six versions of each page, bootstrap by document. Medium simulated damage cut recall@5 from 0.739
  to 0.463 (−0.276, 95 % CI −0.368 to −0.189); clean scans cost 0.045 (0.000 to 0.098). Two of three retrieval hypotheses
  were not supported and are reported as such.
- **Data engineer angle.** Built versioned indexes with pinned reads and a scheduled Dagster job that builds
  each new version beside the live one and promotes it only if a leak audit and a recall regression gate pass.
- **Security angle.** Found and closed a side channel in which BM25 word rarity, counted over hidden documents,
  let result order reveal how many of them held a word; added a test that requires identical rankings when
  only hidden text changes.

## Which roles this supports

- [x] Data Scientist / ML
- [x] AI Engineer (LLM/NLP/CV)
- [x] Data Engineer
- [ ] Data Analyst / Python Developer

## Keywords this project earns

Only what the repo uses and can be questioned on: access control in retrieval, BM25, dense embeddings (bge-small),
hybrid search, OCR (PP-OCRv5, ONNX Runtime), structured extraction with a local LLM (Ollama, Qwen2.5 7B),
FastAPI, JWT, Streamlit, Dagster, Docker Compose, index versioning, regression gates, recall@k, nDCG,
pre-registration, cluster bootstrap, McNemar test, `uv`, `pytest`, `ruff`, GitHub Actions.
