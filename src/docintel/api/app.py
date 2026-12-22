"""Routes. Collaborators are passed in; only `build_app` imports the real ones."""

import json
import secrets
from collections.abc import Collection
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from prometheus_client import CollectorRegistry

from .._vendor.obs.logging_setup import configure_logging
from .._vendor.obs.metrics import Metrics
from .._vendor.obs.middleware import ObservabilityMiddleware, metrics_response
from ..config import Settings, get_settings
from ..contracts import IndexManifest, Principal, QueryService
from . import auth, schemas
from .answer import Answerer, Reply, build_answerer
from .audit import AuditLog
from .guard import Guard
from .throttle import Throttle

NO_MATCH_NOTICE = "Nothing in the documents you can read matched this question."
RESULT_NAMES = ("scan", "hypotheses", "extraction", "acl_audit", "nightly")

_oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def create_app(
    service: QueryService,
    users: auth.UserStore,
    answerer: Answerer,
    settings: Settings,
    *,
    metrics_token: str | None = None,
    reserved_names: Collection[str] = (),
) -> FastAPI:
    """`reserved_names` cannot be self-registered: access rules may already name them."""
    app = FastAPI(title="doc-intelligence")
    metrics = Metrics(CollectorRegistry())
    # Added last is outermost: the guard must see a request before it is logged or counted.
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    app.add_middleware(Guard)

    audit = AuditLog(settings.audit_log)
    per_account = Throttle(limit=10)
    per_address = Throttle(limit=30)
    registrations = Throttle(limit=10)
    # Checked when the name is unknown, so that path costs the same as a wrong password.
    dummy_hash = auth.hash_password(secrets.token_urlsafe(24))

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default reply echoes the input, which here can be a password.
        errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, 422)

    def throttle(limiter: Throttle, key: str) -> None:
        wait = limiter.hit(key)
        if wait:
            raise HTTPException(429, "Too many attempts", headers={"Retry-After": str(wait)})

    def address(request: Request) -> str:
        # Not X-Forwarded-For: a client could rewrite it to get a fresh budget.
        return request.client.host if request.client else "unknown"

    def find(user_id: str) -> auth.UserRecord | None:
        try:
            return users.get(user_id)
        except KeyError:
            return None

    def current_user(
        token: Annotated[str | None, Depends(_oauth2)],
    ) -> tuple[auth.UserRecord, Principal]:
        """Looked up on every request, so deletion and revocation apply at once."""
        user_id = auth.read_token(token, settings) if token else None
        record = find(user_id) if user_id else None
        if record is not None:
            try:
                return record, users.principal(user_id)
            except KeyError:  # deleted between the two lookups
                pass
        raise _unauthorized("Could not validate credentials")

    CurrentUser = Annotated[tuple[auth.UserRecord, Principal], Depends(current_user)]

    @app.post("/auth/register", status_code=201)
    def register(body: schemas.Registration, request: Request) -> schemas.Me:
        throttle(registrations, address(request))
        user_id = auth.user_id_for(body.username)
        hashed = auth.hash_password(body.password)
        taken = HTTPException(409, "That username is taken")
        if user_id in reserved_names:
            raise taken
        try:
            users.add_user(user_id, body.username, hashed)
        except ValueError:
            raise taken from None
        groups = sorted(users.principal(user_id).groups)
        return schemas.Me(user_id=user_id, display_name=body.username, groups=groups)

    @app.post("/auth/login")
    def login(
        request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()]
    ) -> schemas.Token:
        # Cut before it becomes a throttle key; no registrable name is longer than 64.
        user_id = auth.user_id_for(form.username[:65])
        throttle(per_address, address(request))
        throttle(per_account, user_id)
        record = find(user_id)
        # A user with no password set must cost the same as any other failure.
        hashed = record.password_hash if record else ""
        matched = auth.check_password(form.password, hashed or dummy_hash)
        if not hashed or not matched:
            raise _unauthorized("Incorrect username or password")
        return schemas.Token(access_token=auth.create_token(user_id, settings))

    @app.get("/me")
    def me(user: CurrentUser) -> schemas.Me:
        record, principal = user
        return schemas.Me(
            user_id=principal.user_id,
            display_name=record.display_name,
            groups=sorted(principal.groups),
        )

    @app.post("/query")
    def query(body: schemas.Query, request: Request, user: CurrentUser) -> schemas.QueryReply:
        _, principal = user
        if body.version and body.version not in {m.version for m in service.versions()}:
            raise HTTPException(404, "Unknown index version")
        result = service.query(body.question, principal, arm=body.arm, k=body.k, pin=body.version)
        # `result.candidate_ids` is for audits and is deliberately not read here.
        hits = result.hits[: body.k]
        reply = answerer(body.question, hits) if hits else Reply(None, NO_MATCH_NOTICE)
        audit.record(
            request_id=request.state.request_id,
            user_id=principal.user_id,
            question=body.question,
            version=result.index_version,
            arm=result.arm,
            chunk_ids=[h.chunk_id for h in hits],
        )
        return schemas.QueryReply(
            arm=result.arm,
            k=body.k,
            version=result.index_version,
            passages=[
                schemas.Passage(
                    n=n,
                    chunk_id=h.chunk_id,
                    doc_id=h.doc_id,
                    title=h.title,
                    url=h.url,
                    heading_path=list(h.heading_path),
                    text=h.text,
                )
                for n, h in enumerate(hits, 1)
            ],
            answer=reply.answer,
            notice=reply.notice,
        )

    @app.get("/versions", dependencies=[Depends(current_user)])
    def versions() -> list[schemas.Version]:
        current = service.current_version()
        return [
            schemas.Version(
                version=m.version,
                built_at=m.built_at,
                chunker=m.chunker,
                embed_model=m.embed_model,
                current=m.version == current,
            )
            for m in service.versions()
        ]

    @app.get("/results/{name}", dependencies=[Depends(current_user)])
    def results(name: str):
        # The name is matched against a fixed list before it gets near a path.
        if name not in RESULT_NAMES:
            raise HTTPException(404, "No such result")
        path = settings.results_dir / f"{name}.json"
        if not path.is_file():
            raise HTTPException(404, "No such result")
        return _without_examples(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        try:
            service.current_version()
        except Exception:  # any reason the index cannot be read means not ready
            return JSONResponse({"status": "not ready"}, 503)
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    def scrape(token: Annotated[str | None, Depends(_oauth2)]):
        if metrics_token and not secrets.compare_digest(
            (token or "").encode(), metrics_token.encode()
        ):
            raise _unauthorized("Could not validate credentials")
        return metrics_response(metrics)

    return app


def _without_examples(value):
    """A failed audit quotes the leaked chunk and who got it. That stays on the server."""
    if isinstance(value, dict):
        return {k: _without_examples(v) for k, v in value.items() if k != "examples"}
    if isinstance(value, list):
        return [_without_examples(v) for v in value]
    return value


@lru_cache(maxsize=4)
def _embedder(model: str, dim: int):
    from .._vendor.rag.dense import SentenceTransformerEmbedder
    from ..fixtures import HashEmbedder

    if model.startswith("hash-"):
        return HashEmbedder(dim)
    return SentenceTransformerEmbedder(model)


def _embedder_for(manifest: IndexManifest):
    return _embedder(manifest.embed_model, manifest.embed_dim)


def build_app() -> FastAPI:
    from ..acl import UserStore, generate_users
    from ..query_pipeline import IndexQueryService

    configure_logging()
    settings = get_settings()
    return create_app(
        IndexQueryService(settings.index_dir, _embedder_for),
        UserStore(settings.users_path),
        build_answerer(settings),
        settings,
        metrics_token=settings.metrics_token or None,
        reserved_names={u.user_id for u in generate_users(0)},
    )
