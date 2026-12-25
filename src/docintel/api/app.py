"""Routes. Collaborators are passed in; only `build_app` imports the real ones."""

import ipaddress
import json
import logging
import secrets
import threading
from collections.abc import Callable, Collection
from contextlib import asynccontextmanager
from functools import lru_cache
from importlib.util import find_spec
from typing import Annotated, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from prometheus_client import CollectorRegistry

from .. import index_format
from .._vendor.obs.logging_setup import configure_logging
from .._vendor.obs.metrics import Metrics
from .._vendor.obs.middleware import ObservabilityMiddleware, metrics_response
from ..acl import RestrictionsError
from ..config import Settings, get_settings
from ..contracts import IndexManifest, Principal, QueryService
from . import auth, schemas
from .answer import BUSY_NOTICE, Answerer, Reply, build_answerer, passages_only
from .audit import AuditLog
from .guard import Guard
from .throttle import InFlight, Throttle

NO_MATCH_NOTICE = "Nothing in the documents you can read matched this question."
RESULT_NAMES = ("scan", "hypotheses", "extraction", "acl_audit")
# What the web app shows. The rest of the audit file counts things across the whole corpus.
AUDIT_FIELDS = ("checked", "candidate_leaks", "result_leaks", "control_caught")
ADDRESS_HEADER = "X-Client-Address"
SECRET_HEADER = "X-Proxy-Secret"
WARM_RETRY_SECONDS = 10.0

log = logging.getLogger(__name__)
_oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/login", auto_error=False)


class Service(QueryService, Protocol):
    """The query service, plus what the API needs to enforce access."""

    def restrictions_fingerprint(self) -> str: ...

    def named_users(self) -> Collection[str]: ...


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


def create_app(
    service: Service,
    users: auth.UserStore,
    answerer: Answerer,
    settings: Settings,
    *,
    metrics_token: str | None = None,
    reserved_names: Collection[str] = (),
    warm: Callable[[], object] | None = None,
) -> FastAPI:
    """`reserved_names` cannot be self-registered, and nor can any name the index or the
    restrictions mention: access rules may already name them.

    `warm` does the slow loading. It runs once the server starts, beside it, and `/readyz`
    refuses until it has succeeded. A failure (no index yet, no network) is tried again."""
    # `loading` is set from the start of the server until the first try ends, either way.
    warmed, loading, stopping = (threading.Event() for _ in range(3))

    def warm_up() -> None:
        while not stopping.is_set():
            try:
                warm()
            except Exception as exc:
                log.warning("warm-up failed, will retry: %r", exc)
                loading.clear()
                stopping.wait(WARM_RETRY_SECONDS)
            else:
                warmed.set()
                loading.clear()
                return

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warm is not None:
            loading.set()
            threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
        yield
        stopping.set()

    app = FastAPI(title="doc-intelligence", lifespan=lifespan)
    metrics = Metrics(CollectorRegistry())
    # Added last is outermost: the guard must see a request before it is logged or counted.
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    app.add_middleware(Guard)

    audit = AuditLog(settings.audit_log)
    per_account = Throttle(limit=10)  # one account from one address
    account_anywhere = Throttle(limit=100)  # slows guessing spread over many addresses
    per_address = Throttle(limit=30)
    registrations = Throttle(limit=10)
    in_flight = InFlight(settings.query_in_flight_per_user)
    answering = threading.BoundedSemaphore(settings.answer_concurrency)
    # Checked when the name is unknown, so that path costs the same as a wrong password.
    dummy_hash = auth.hash_password(secrets.token_urlsafe(24))

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default reply echoes the input, which here can be a password.
        errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, 422)

    @app.exception_handler(RestrictionsError)
    async def rules_unknown(request: Request, exc: RestrictionsError) -> JSONResponse:
        log.error("access restrictions cannot be read: %s", exc)
        return JSONResponse({"detail": "Access rules cannot be read, so nothing is served"}, 503)

    def throttle(limiter: Throttle, key: str | tuple[str, str]) -> None:
        wait = limiter.hit(key)
        if wait:
            raise HTTPException(429, "Too many attempts", headers={"Retry-After": str(wait)})

    def address(request: Request) -> str:
        # A forwarded address counts only from a holder of the secret: anyone else could
        # rewrite it to get a fresh budget.
        given = request.headers.get(SECRET_HEADER, "")
        secret = settings.proxy_secret
        if secret and secrets.compare_digest(given.encode(), secret.encode()):
            try:
                return str(ipaddress.ip_address(request.headers.get(ADDRESS_HEADER, "")))
            except ValueError:
                pass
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
        claims = auth.read_token(token, settings) if token else None
        if claims is None:
            raise _unauthorized("Could not validate credentials")
        return account(*claims)

    def account(user_id: str, account_id: str) -> tuple[auth.UserRecord, Principal]:
        record = find(user_id)
        # A name that was deleted and registered again has another account id.
        if record is not None and secrets.compare_digest(
            record.account_id.encode(), account_id.encode()
        ):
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
        if user_id in reserved_names or user_id in service.named_users():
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
        throttle(per_account, (user_id, address(request)))
        throttle(account_anywhere, user_id)
        record = find(user_id)
        # A user with no password set must cost the same as any other failure.
        hashed = record.password_hash if record else ""
        matched = auth.check_password(form.password, hashed or dummy_hash)
        if not hashed or not matched:
            raise _unauthorized("Incorrect username or password")
        token = auth.create_token(user_id, record.account_id, settings)
        return schemas.Token(access_token=token)

    @app.get("/me")
    def me(user: CurrentUser) -> schemas.Me:
        record, principal = user
        return schemas.Me(
            user_id=principal.user_id,
            display_name=record.display_name,
            groups=sorted(principal.groups),
        )

    def write_answer(question: str, hits) -> Reply:
        if not hits:
            return Reply(None, NO_MATCH_NOTICE)
        if answerer is passages_only:
            return answerer(question, hits)
        # Never wait for the model: waiting requests would hold the threads that every
        # other route needs.
        if not answering.acquire(blocking=False):
            return Reply(None, BUSY_NOTICE)
        try:
            return answerer(question, hits)
        finally:
            answering.release()

    def retrieve(body: schemas.Query, principal: Principal):
        try:
            return service.query(body.question, principal, arm=body.arm, k=body.k, pin=body.version)
        except index_format.UnknownVersionError:
            if body.version:
                raise HTTPException(404, "Unknown index version") from None
            raise HTTPException(503, "No index version is ready to be searched") from None
        except index_format.IndexFormatError as exc:
            log.error("index version cannot be read: %s", exc)
            raise HTTPException(503, "This index version cannot be read") from None

    def answer_under_current_access(body: schemas.Query, record, principal: Principal):
        """Access can be cut while a slow answer is written, so it is read again before
        anything is returned. A change means one fresh run."""
        for _ in range(2):
            before = service.restrictions_fingerprint()
            result = retrieve(body, principal)
            # `result.candidate_ids` is for audits and is deliberately not read here.
            hits = result.hits[: body.k]
            reply = write_answer(body.question, hits)
            now = account(principal.user_id, record.account_id)[1]
            if now.groups == principal.groups and service.restrictions_fingerprint() == before:
                return principal, result, hits, reply
            principal = now
        raise HTTPException(503, "Your access changed while this was answered. Ask again.")

    @app.post("/query")
    def query(body: schemas.Query, request: Request, user: CurrentUser) -> schemas.QueryReply:
        record, principal = user
        if loading.is_set():
            # Waiting here would outlast the caller's timeout and hold one of their slots.
            # After a failure the question goes on, so its error can say what is wrong.
            raise HTTPException(503, "Still starting", headers={"Retry-After": "5"})
        with in_flight.slot(principal.user_id) as free:
            if not free:
                raise HTTPException(429, "Too many questions at once", headers={"Retry-After": "5"})
            principal, result, hits, reply = answer_under_current_access(body, record, principal)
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
        data = json.loads(path.read_text(encoding="utf-8"))
        if name == "acl_audit":
            return {key: data[key] for key in AUDIT_FIELDS if key in data}
        return _without_examples(data)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if warm is not None and not warmed.is_set():
            return JSONResponse({"status": "not ready"}, 503)
        try:
            service.restrictions_fingerprint()
            current = service.current_version()
            live = next((m for m in service.versions() if m.version == current), None)
            if live is None:
                raise index_format.UnknownVersionError(current)
            if not _can_embed(live.embed_model):
                raise RuntimeError(f"{live.embed_model} needs the `embed` extra")
        except Exception as exc:  # any reason a question would fail means not ready
            log.warning("not ready: %r", exc)
            return JSONResponse({"status": "not ready"}, 503)
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    def scrape(token: Annotated[str | None, Depends(_oauth2)]):
        if metrics_token:
            allowed = secrets.compare_digest((token or "").encode(), metrics_token.encode())
        else:
            allowed = settings.metrics_anonymous
        if not allowed:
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


def _can_embed(model: str) -> bool:
    return model.startswith("hash-") or find_spec("sentence_transformers") is not None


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
    from ..query_pipeline import IndexQueryService, embed_on_one_thread

    configure_logging()
    settings = get_settings()
    service = IndexQueryService(settings.index_dir, _embedder_for)

    def warm() -> None:
        embed_on_one_thread()  # imports torch, so it is slow too
        service.warm()

    return create_app(
        service,
        UserStore(settings.users_path),
        build_answerer(settings),
        settings,
        metrics_token=settings.metrics_token or None,
        reserved_names={u.user_id for u in generate_users(0)},
        warm=warm,
    )
