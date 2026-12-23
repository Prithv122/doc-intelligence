"""Command line. Each command loads only what it needs, so the light ones start fast."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

INDEX_DIR = Path("index")
STUDY_DIR = Path("data/index_cache/study")
OCR_CACHE = Path("data/ocr_cache")
SCANS = Path("data/scan")
RESULTS = Path("results")
BASELINE = Path("results/baseline.json")
BGE = "BAAI/bge-small-en-v1.5"
ACL_SEED = 48
FIXTURE = Path("tests/fixtures/mini_corpus")


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _embedder(name: str):
    if name.startswith("hash"):
        from docintel.fixtures import HashEmbedder

        return HashEmbedder()
    from docintel._vendor.rag.dense import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(name)


def _service(index_dir: Path, embedder, version: str | None = None):
    from docintel.query_pipeline import IndexQueryService, embed_on_one_thread

    embed_on_one_thread()
    return IndexQueryService(index_dir, lambda _manifest: embedder, version=version)


def _fixture_inputs():
    from docintel.contracts import Document

    def rows(name: str) -> list[dict]:
        text = (FIXTURE / name).read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    documents = [Document.from_dict(r) for r in rows("documents.jsonl")]
    return documents, rows("questions.jsonl")


# -- index ----------------------------------------------------------------
def index_build(args) -> int:
    from docintel import study
    from docintel.acl import generate_acls
    from docintel.index_pipeline import build_index, live_vectors

    documents = study.load_corpus(args.corpus)
    embedder = _embedder(args.embedder)
    precomputed = study.reuse_vectors(args.reuse) if args.reuse else None
    if args.reuse_live:
        precomputed = live_vectors(args.index_dir, embedder.name, args.embed_version)
        print(f"{len(precomputed)} live vectors can be reused", flush=True)
    manifest = build_index(
        documents,
        lambda chunks: generate_acls(chunks, ACL_SEED),
        embedder,
        args.version,
        args.index_dir,
        embed_version=args.embed_version,
        make_current=not args.no_current,
        precomputed=precomputed,
    )
    print(f"built {manifest.version}: {manifest.n_chunks} chunks, {manifest.embed_model}")
    return 0


def index_list(args) -> int:
    from docintel import index_format

    current = index_format.read_current(args.index_dir)
    for m in index_format.list_versions(args.index_dir):
        mark = "*" if m.version == current else " "
        print(f"{mark} {m.version}  {m.n_chunks} chunks  {m.embed_model}  {m.built_at}")
    return 0


def index_use(args) -> int:
    from docintel import index_format

    index_format.set_current(args.index_dir, args.version)
    print(f"current version is {args.version}")
    return 0


# -- access ---------------------------------------------------------------
def _restrictions(index_dir: Path):
    from docintel.acl import RESTRICTIONS_FILE, RestrictionStore

    return RestrictionStore(index_dir / RESTRICTIONS_FILE)


def acl_init(args) -> int:
    wrote = _restrictions(args.index_dir).create()
    print("created an empty restrictions file" if wrote else "already there, left as it is")
    return 0


def _change_restrictions(change) -> int:
    from docintel.acl import RestrictionsError

    try:
        change()
    except RestrictionsError as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


def acl_restrict(args) -> int:
    from docintel import index_format

    # A misspelt id would restrict nothing while looking as if it had worked.
    known: set[str] = set()
    for manifest in index_format.list_versions(args.index_dir):
        path = args.index_dir / manifest.version / "chunks.jsonl"
        try:
            text = path.read_text(encoding="utf-8")
            known |= {json.loads(line)["doc_id"] for line in text.splitlines()}
        except (OSError, ValueError, KeyError) as exc:
            print(f"warning: cannot read {path}: {type(exc).__name__}", file=sys.stderr)
    if args.doc_id not in known:
        unsure = f"{args.doc_id!r} is not in any index version that can be read"
        if not args.force:
            print(f"{unsure}; to restrict it anyway, add --force", file=sys.stderr)
            return 2
        print(f"warning: {unsure}", file=sys.stderr)
    code = _change_restrictions(
        lambda: _restrictions(args.index_dir).restrict(args.doc_id, allow_groups=args.group)
    )
    if not code:
        print(f"{args.doc_id}: only {args.group}" if args.group else f"{args.doc_id}: withdrawn")
    return code


def acl_clear(args) -> int:
    return _change_restrictions(lambda: _restrictions(args.index_dir).clear(args.doc_id))


def acl_audit(args) -> int:
    from docintel import index_format
    from docintel.acl import generate_acls, generate_users
    from docintel.acl.audit import audit
    from docintel.evalx import access, nightly
    from docintel.evalx.retrieval import ChunkSpan, gold_for

    if args.fixture:
        import tempfile

        from docintel.index_pipeline import build_index

        documents, rows = _fixture_inputs()
        embedder = _embedder("hash")
        folder = tempfile.TemporaryDirectory(dir=args.scratch)
        index_dir = Path(folder.name)
        build_index(
            documents,
            lambda chunks: generate_acls(chunks, ACL_SEED),
            embedder,
            "fixture",
            index_dir,
            embed_version="1",
        )
        gold = {r["question"]: (r["question"], set(r["gold"])) for r in rows}
        texts = [r["question"] for r in rows]
        version = "fixture"
    else:
        from docintel import study
        from docintel._vendor.rag.groundtruth import load_questions

        index_dir = args.index_dir
        version = index_format.read_current(index_dir)
        questions = load_questions(study.QUESTIONS)
        texts = [q.text for q in questions]
    index = index_format.load_index(index_dir, version)
    if not args.fixture:
        embedder = _embedder(index.manifest.embed_model)
        spans = [ChunkSpan(c.chunk_id, c.doc_id, c.start, c.end) for c in index.chunks]
        gold = {q.qid: (q.text, gold_for(q, spans)) for q in questions if q.is_answerable}
    embedder = access.RememberedQueries(embedder)
    service = _service(index_dir, embedder)
    people = [u.principal() for u in generate_users(ACL_SEED)]
    # The rules are generated again, not read back: the index must match what was meant.
    rules = generate_acls(index.chunks, ACL_SEED)
    live = _restrictions(index_dir).snapshot().rules
    found = audit(
        service,
        people,
        texts,
        rules,
        nightly.AUDIT_ARMS,
        nightly.AUDIT_KS,
        restrictions=live,
    )
    outsider = next(p for p in people if p.user_id == "eve")
    report = access.access_report(
        found,
        caught=access.control_caught(service, outsider, texts, rules),
        cost=access.late_filter_cost(service, index, embedder, people, gold),
        context={
            "users": len(people),
            "questions": len(texts),
            "chunks": len(index.chunks),
            "live_restrictions": len(live),
            "index_source_sha": index.manifest.source_sha,
        },
    )
    if args.fixture:
        folder.cleanup()
    else:
        _write_json(args.results / "acl_audit.json", report)
    print(json.dumps(report, indent=1))
    print(f"leaks: {found.candidate_leaks + found.result_leaks}")
    for example in found.examples:
        print(example, file=sys.stderr)
    return 0 if found.passed and report["control_caught"] else 1


def users_seed(args) -> int:
    from docintel._vendor.auth.security import hash_password
    from docintel.acl import UserStore, generate_users
    from docintel.api.auth import MAX_PASSWORD_BYTES, MIN_PASSWORD_BYTES

    password = os.environ.get("DOCINTEL_DEMO_PASSWORD") or getpass.getpass("Demo password: ")
    if not MIN_PASSWORD_BYTES <= len(password.encode("utf-8")) <= MAX_PASSWORD_BYTES:
        print(f"use {MIN_PASSWORD_BYTES} to {MAX_PASSWORD_BYTES} bytes", file=sys.stderr)
        return 2
    store = UserStore(args.users)
    for user in generate_users(ACL_SEED):
        store.add_user(user.user_id, user.display_name, hash_password(password))
        store.set_groups(user.user_id, user.groups)
        print(f"{user.user_id}: {', '.join(sorted(user.groups)) or 'no groups'}")
    return 0


def query(args) -> int:
    from docintel import index_format
    from docintel.acl import UserStore

    version = args.pin or index_format.read_current(args.index_dir)
    model = next(
        (m.embed_model for m in index_format.list_versions(args.index_dir) if m.version == version),
        BGE,
    )
    service = _service(args.index_dir, _embedder(model))
    principal = UserStore(args.users).principal(args.user)
    result = service.query(args.question, principal, arm=args.arm, k=args.k, pin=args.pin)
    if not result.hits:
        print("nothing found in the documents this user can read")
    for n, hit in enumerate(result.hits, 1):
        print(f"[{n}] {' > '.join((hit.title, *hit.heading_path))}\n    {hit.url}")
    return 0


# -- scan study -----------------------------------------------------------
def _scan_targets(split_name: str):
    from docintel import study

    if split_name == "extraction":
        from docintel.extraction.inputs import load_inputs

        return load_inputs().documents
    documents, split = study.load_split()
    wanted = set(split.dev_docs if split_name == "dev" else split.scan_docs)
    return [d for d in documents if d.doc_id in wanted]


def _shard(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    if not 1 <= index <= count:
        raise argparse.ArgumentTypeError("use INDEX/COUNT, for example 1/3")
    return index, count


def scan_run(args) -> int:
    from statistics import median

    from docintel import study
    from docintel.contracts import CONDITIONS
    from docintel.scan.errors import cer, wer
    from docintel.scan.reader import PaddleReader
    from docintel.scan.run import scan_corpus

    documents = _scan_targets(args.split)
    index, count = args.shard
    documents = documents[index - 1 :: count]
    conditions = args.conditions or CONDITIONS

    def progress(done: int, total: int, doc_id: str, condition: str) -> None:
        print(f"{done}/{total} {condition} {doc_id}", flush=True)

    found = scan_corpus(documents, conditions, PaddleReader(), args.cache, progress)
    for failure in found.failures:
        print(f"FAILED {failure}", file=sys.stderr)
    if found.failures:
        return 1
    if count > 1:
        print("shard done; run without --shard to assemble the results from the cache")
        return 0
    study.save_scans(SCANS / f"{args.split}.jsonl.gz", found.scans.values())
    errors = {}
    for condition in conditions:
        if condition.startswith("ocr_") and "textlayer" in conditions:
            pairs = [
                (found.scans[d.doc_id, "textlayer"].text, found.scans[d.doc_id, condition].text)
                for d in documents
            ]
            errors[condition] = {
                "cer": cer(pairs),
                "wer": wer(pairs),
                "median_document_cer": median(cer([p]) for p in pairs),
                "documents": len(pairs),
            }
    _write_json(args.results / f"ocr_errors_{args.split}.json", errors)
    print(json.dumps(errors, indent=1))
    return 0


def study_score(args) -> int:
    import shutil

    from docintel import study
    from docintel.contracts import CONDITIONS
    from docintel.evalx import hypotheses, report
    from docintel.evalx.access import RememberedQueries
    from docintel.evalx.retrieval import by_arm, clusters_for, score_condition
    from docintel.evalx.testguard import check_test_run, claim_test_run
    from docintel.index_pipeline import build_index_from_chunks

    documents, split = study.load_split()
    scans = study.load_scans(SCANS / "test.jsonl.gz")
    expected = {(d, c) for d in split.scan_docs for c in CONDITIONS}
    if {(s.doc_id, s.condition) for s in scans} != expected:
        print("the recovered text is incomplete; run `docintel scan run` first", file=sys.stderr)
        return 2
    check_test_run(Path("."), reason=args.reason)  # before hours of work, not after
    embedder = RememberedQueries(_embedder(BGE))
    precomputed = study.reuse_vectors(args.reuse) if args.reuse else None
    # Everything slow or likely to fail is built before the one test run is claimed.
    built = {}
    for condition in CONDITIONS:
        chosen = {s.doc_id: s for s in scans if s.condition == condition}
        chunks, spans = study.condition_chunks(documents, chosen)
        folder = STUDY_DIR / condition
        shutil.rmtree(folder, ignore_errors=True)
        build_index_from_chunks(
            chunks,
            study.study_acls,
            embedder,
            "study",
            folder,
            embed_version="1",
            precomputed=precomputed,
        )
        built[condition] = (folder, spans, len(chunks))
        print(f"indexed {condition}: {len(chunks)} chunks", flush=True)

    claim_test_run(Path("."), reason=args.reason)
    rows = {}
    for condition, (folder, spans, _) in built.items():
        service = _service(folder, embedder)
        rows[condition] = score_condition(service, study.READER, split.questions, spans, study.ARMS)
        print(f"scored {condition}", flush=True)
    clusters = clusters_for(split.questions)
    _write_json(args.results / "scan_rows.json", rows)
    summary = report.scan_summary(rows, clusters)
    summary["chunks"] = {c: n for c, (_, _, n) in built.items()}
    _write_json(args.results / "scan.json", summary)
    recall = {c: by_arm(r, "recall@5") for c, r in rows.items()}
    decided = hypotheses.decide_retrieval(recall, clusters)
    _write_json(args.results / "hypotheses.json", {"hypotheses": decided})
    print(json.dumps(decided, indent=1))
    print("H4 also needs these scores: run `docintel extract score` next")
    return 0


# -- extraction -----------------------------------------------------------
def extract_run(args) -> int:
    from docintel import study
    from docintel.extraction.inputs import load_inputs
    from docintel.extraction.providers import CachedProvider, OllamaProvider
    from docintel.extraction.run import extract_condition

    inputs = load_inputs()
    documents = [d for d in inputs.documents if d.doc_id in inputs.hand_labels]
    scans = study.load_scans(SCANS / "extraction.jsonl.gz")
    inner = OllamaProvider(args.model, num_ctx=args.num_ctx, num_predict=args.num_predict)
    provider = CachedProvider(inner, Path("data/extraction/cache"), replay_only=args.replay)
    for condition in args.conditions:
        texts = {s.doc_id: s.text for s in scans if s.condition == condition}
        rows = extract_condition(
            documents,
            texts,
            provider,
            condition,
            out_path=args.results / f"extraction_{condition}.jsonl",
        )
        print(condition, sum(r["n_settings"] for r in rows), "settings", flush=True)
    return 0


def extract_score(args) -> int:
    from docintel import study
    from docintel._vendor.rag.groundtruth import load_questions
    from docintel.evalx import hypotheses
    from docintel.evalx.retrieval import by_arm, clusters_for
    from docintel.extraction.inputs import load_inputs
    from docintel.extraction.score import score_condition

    inputs = load_inputs()
    counts, detail = {}, {}
    for condition in args.conditions:
        path = args.results / f"extraction_{condition}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        scored = score_condition(
            rows, inputs.hand_labels, inputs.oracle, inputs.originals, inputs.absent_labels
        )
        counts[condition] = {d: (c.tp, c.fp, c.fn) for d, c in scored.documents.items()}
        detail[condition] = scored.to_dict()
    _write_json(args.results / "extraction.json", {"conditions": counts})
    _write_json(args.results / "extraction_detail.json", detail)
    rows = json.loads((args.results / "scan_rows.json").read_text(encoding="utf-8"))
    scored_ids = {r["qid"] for r in rows["markdown"]}
    questions = [q for q in load_questions(study.QUESTIONS) if q.qid in scored_ids]
    recall = {c: by_arm(r, "recall@5") for c, r in rows.items()}
    h4 = hypotheses.decide_h4(recall, clusters_for(questions), counts)
    path = args.results / "hypotheses.json"
    kept = [
        h for h in json.loads(path.read_text(encoding="utf-8"))["hypotheses"] if h["id"] != "H4"
    ]
    _write_json(path, {"hypotheses": [*kept, h4]})
    print(json.dumps(h4, indent=1))
    return 0


# -- nightly, report, serve -----------------------------------------------
def eval_nightly(args) -> int:
    from docintel import index_format, study
    from docintel._vendor.rag.groundtruth import load_questions
    from docintel.acl import generate_acls, generate_users
    from docintel.evalx.access import RememberedQueries
    from docintel.evalx.nightly import run_nightly
    from docintel.evalx.retrieval import ChunkSpan

    version = args.version or index_format.read_current(args.index_dir)
    index = index_format.load_index(args.index_dir, version)
    embedder = RememberedQueries(_embedder(index.manifest.embed_model))
    questions = [q for q in load_questions(study.QUESTIONS) if q.is_answerable]
    people = [u.principal() for u in generate_users(ACL_SEED)]
    code = run_nightly(
        _service(args.index_dir, embedder, version),
        next(p for p in people if p.user_id == "ada"),
        questions,
        [ChunkSpan(c.chunk_id, c.doc_id, c.start, c.end) for c in index.chunks],
        args.baseline,
        args.results / "nightly.json",
        principals=people,
        acls=generate_acls(index.chunks, ACL_SEED),
        restrictions=_restrictions(args.index_dir).snapshot().rules,
    )
    report = json.loads((args.results / "nightly.json").read_text(encoding="utf-8"))
    print(f"{version}: {report['status']} (exit {code})", report.get("error", ""))
    if args.promote and code == 0:
        index_format.set_current(args.index_dir, version)
        print(f"current version is {version}")
    return code


def eval_accept(args) -> int:
    """The last nightly scores become the baseline the next ones are held to."""
    found = json.loads((args.results / "nightly.json").read_text(encoding="utf-8"))
    if "candidates" not in found or found["status"] == "leak":
        print("the last nightly run has no scores that could be accepted", file=sys.stderr)
        return 2
    _write_json(args.baseline, found["candidates"])
    print(f"baseline is now {found['candidates'][0]['index_version']}")
    return 0


def report_readme(args) -> int:
    from docintel.evalx.report import build_tables, render_readme

    path = Path("README.md")
    old = path.read_text(encoding="utf-8")
    new = render_readme(old, build_tables(args.results))
    if args.check:
        print("README tables match results/" if new == old else "README tables are out of date")
        return int(new != old)
    path.write_text(new, encoding="utf-8", newline="\n")
    return 0


def serve(args) -> int:
    import uvicorn

    uvicorn.run(
        "docintel.api:build_app",
        factory=True,
        host=args.host,
        port=args.port,
        access_log=False,
        # Otherwise a local caller could name its own address and escape the login limits.
        proxy_headers=False,
    )
    return 0


def parser() -> argparse.ArgumentParser:
    from docintel.contracts import CONDITIONS

    top = argparse.ArgumentParser(prog="docintel", description=__doc__)
    groups = top.add_subparsers(dest="group", required=True)

    def command(where, name: str, run, summary: str) -> argparse.ArgumentParser:
        p = where.add_parser(name, help=summary, description=summary)
        p.set_defaults(run=run)
        p.add_argument("--index-dir", type=Path, default=INDEX_DIR)
        p.add_argument("--results", type=Path, default=RESULTS)
        return p

    def group(name: str, summary: str):
        return groups.add_parser(name, help=summary).add_subparsers(dest="command", required=True)

    index = group("index", "build and choose index versions")
    p = command(index, "build", index_build, "build a new index version")
    p.add_argument("--version", default="v1")
    p.add_argument("--corpus", type=Path, default=Path("data/corpus/docs.jsonl.gz"))
    p.add_argument("--embedder", default=BGE, help="a sentence-transformers model, or `hash`")
    p.add_argument("--embed-version", default="1")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--reuse", type=Path, help="a production-rag `heading` index to take vectors of"
    )
    source.add_argument(
        "--reuse-live", action="store_true", help="embed only text the live version does not hold"
    )
    p.add_argument("--no-current", action="store_true", help="build without switching to it")
    command(index, "list", index_list, "list versions; * marks the current one")
    p = command(index, "use", index_use, "switch the current version")
    p.add_argument("version")

    acl = group("acl", "audit and restrict access")
    p = command(acl, "audit", acl_audit, "check every user, question, arm and k for leaks")
    p.add_argument("--fixture", action="store_true", help="use the 12-document test corpus")
    p.add_argument("--scratch", type=Path, help="where the fixture index is built")
    p = command(acl, "restrict", acl_restrict, "narrow a document now, for every version")
    p.add_argument("doc_id")
    p.add_argument("--group", action="append", default=[], help="no --group withdraws it")
    p.add_argument("--force", action="store_true", help="restrict an id no version confirms")
    p = command(acl, "clear", acl_clear, "remove a live restriction")
    p.add_argument("doc_id")
    command(acl, "init", acl_init, "create an empty restrictions file if there is none")

    users = group("users", "demo accounts")
    p = command(users, "seed", users_seed, "create the six synthetic users")
    p.add_argument("--users", type=Path, default=Path("data/users.json"))

    p = command(groups, "query", query, "ask as a user")
    p.add_argument("question")
    p.add_argument("--user", required=True)
    p.add_argument("--users", type=Path, default=Path("data/users.json"))
    p.add_argument("--pin")
    p.add_argument("--arm", default="hybrid_score_weighted")
    p.add_argument("-k", type=int, default=5)

    scan = group("scan", "render, damage and read pages")
    p = command(scan, "run", scan_run, "recover text under each condition (slow, resumable)")
    p.add_argument("--split", choices=("dev", "test", "extraction"), required=True)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    p.add_argument("--shard", type=_shard, default=(1, 1), metavar="INDEX/COUNT")
    p.add_argument("--cache", type=Path, default=OCR_CACHE)

    study = group("study", "the scan study")
    p = command(study, "score", study_score, "score the test split (once)")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--reason", help="why the test split is being scored again")

    extract = group("extract", "extraction on recovered text")
    p = command(extract, "run", extract_run, "extract settings with a local model")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["markdown", "ocr_s2"])
    p.add_argument("--model", default="qwen2.5:7b-instruct-q4_K_M")
    p.add_argument("--num-ctx", type=int, default=12_288)
    p.add_argument("--num-predict", type=int, default=3_000)
    p.add_argument("--replay", action="store_true", help="cached replies only")
    p = command(extract, "score", extract_score, "score extraction and decide H4")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["markdown", "ocr_s2"])

    evaluate = group("eval", "regression checks")
    p = command(evaluate, "nightly", eval_nightly, "leak audit plus recall gate; exit 1 on either")
    p.add_argument("--baseline", type=Path, default=BASELINE)
    p.add_argument("--version", help="check this version, not the live one")
    p.add_argument("--promote", action="store_true", help="make it the live version if it passes")

    p = command(evaluate, "accept", eval_accept, "make the last nightly scores the baseline")
    p.add_argument("--baseline", type=Path, default=BASELINE)

    p = command(groups, "report", report_readme, "write the README tables from results/")
    p.add_argument("--check", action="store_true", help="exit 1 if they are out of date")

    p = command(groups, "serve", serve, "run the API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return top


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
