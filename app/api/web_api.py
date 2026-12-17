"""REST API for the web reader (plan suche-lesen-web §2, step 8).

Public (no login): chapter/lecture text, corpus, author and series pages.
Signed in (`Authorization: Bearer <web session token>`): comments, protocol,
handoffs. The session comes from a one-time code that the MCP tool web_login
puts into a link ("Mit Claude anmelden", app/services/web_login.py); a Supabase
access token is still accepted (developer tools, tests). Reads and writes the same tables as the MCP tools,
through app/services/comments_repository.py.
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from app.api.auth import AuthUser, parse_bearer_token
from app.db.session import get_engine
from app.services import comments_repository as repo
from app.services import web_login
from app.services import web_reader_service as reader

router = APIRouter(prefix="/web", tags=["web"])

_bearer = HTTPBearer(auto_error=False)


async def get_web_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> AuthUser:
    """Web session token (from web_login), or a Supabase access token (JWT)."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Nicht angemeldet",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise unauthorized
    token = credentials.credentials
    if token.count(".") == 2:
        return parse_bearer_token(token)
    row = await asyncio.to_thread(web_login.session_user, get_engine(), token)
    if row is None:
        raise unauthorized
    return AuthUser(user_id=row["user_id"], email=row["email"], raw_token=token,
                    client_id=row["client_name"])


CurrentUser = Annotated[AuthUser, Depends(get_web_user)]

_PUBLIC_CACHE = "public, max-age=300"


def _fail(err: repo.CommentError | dict[str, Any]) -> HTTPException:
    if isinstance(err, repo.CommentError):
        code, message = err.code, err.message
        extra: dict[str, Any] = {}
    else:
        code, message = str(err.get("code") or "error"), str(err.get("error") or "error")
        extra = {k: v for k, v in err.items() if k not in ("code", "error")}
    if code.endswith("not_found"):
        http = status.HTTP_404_NOT_FOUND
    elif code == "conflict":
        http = status.HTTP_409_CONFLICT
    else:
        http = 422
    return HTTPException(status_code=http, detail={"code": code, "error": message, **extra})


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------


@router.get("/chapter")
async def get_chapter(
    response: Response,
    source_id: str | None = None,
    segment: str | None = Query(None, description="segment_index or segment_slug; default: first"),
    paragraph_id: str | None = None,
) -> dict[str, Any]:
    """A whole chapter or lecture, by source_id (+ segment) or by one of its paragraph ids."""
    if not paragraph_id and not source_id:
        raise HTTPException(status_code=422, detail={"code": "missing_field", "error": "source_id or paragraph_id"})
    if paragraph_id and not repo.is_uuid(paragraph_id):
        raise HTTPException(status_code=404, detail={"code": "not_found", "error": "paragraph not found"})
    chapter = await asyncio.to_thread(
        reader.load_chapter, get_engine(), source_id=source_id, segment=segment, paragraph_id=paragraph_id
    )
    if chapter is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "error": "chapter not found"})
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return chapter


@router.get("/corpus")
async def get_corpus(response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return await asyncio.to_thread(reader.load_corpus, get_engine())


@router.get("/authors/{slug}")
async def get_author(slug: str, response: Response) -> dict[str, Any]:
    author = await asyncio.to_thread(reader.load_author, get_engine(), slug)
    if author is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "error": "author not found"})
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return author


@router.get("/series/{series_id}")
async def get_series(series_id: str, response: Response) -> dict[str, Any]:
    series = await asyncio.to_thread(reader.load_series, get_engine(), series_id)
    if series is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "error": "series not found"})
    response.headers["Cache-Control"] = _PUBLIC_CACHE
    return series


# ---------------------------------------------------------------------------
# Signed in
# ---------------------------------------------------------------------------


@router.get("/me")
async def me(user: CurrentUser) -> dict[str, Any]:
    return {"user_id": user.user_id, "email": user.email, "client_name": user.client_id}


class LoginExchange(BaseModel):
    code: str = Field(..., max_length=100)


@router.post("/login/exchange")
async def login_exchange(body: LoginExchange) -> dict[str, Any]:
    """Trade a one-time code from web_login for a web session (30 days)."""
    out = await asyncio.to_thread(web_login.exchange_code, get_engine(), body.code)
    if out is None:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Der Anmeldelink ist abgelaufen oder wurde schon benutzt.",
        )
    return out


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(user: CurrentUser) -> Response:
    if user.raw_token.count(".") != 2:
        await asyncio.to_thread(web_login.revoke_session, get_engine(), user.raw_token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


class CommentCreate(BaseModel):
    content: str = ""
    title: str | None = None
    kind: str = "comment"
    from_paragraph_id: str | None = None
    to_paragraph_id: str | None = None
    source_id: str | None = Field(None, description="for a comment on the whole chapter/lecture")
    segment_index: int | None = None
    quote: str | None = None


class CommentUpdate(BaseModel):
    expected_version: int
    title: str | None = None
    content: str | None = None
    status: str | None = None
    from_paragraph_id: str | None = None
    to_paragraph_id: str | None = None
    remove_paragraphs: bool = False


@router.get("/comments")
async def list_comments(
    user: CurrentUser,
    source_id: str | None = None,
    segment: str | None = Query(None, description="segment_index or segment_slug"),
    kind: str | None = None,
    limit: int = Query(200, ge=1, le=200),
) -> dict[str, Any]:
    """All comments of the user; with source_id + segment those of one chapter/lecture."""
    engine = get_engine()
    seg_index: int | None = None
    if source_id and segment is not None:
        def _resolve() -> tuple[int, str | None] | None:
            with engine.connect() as conn:
                return repo.resolve_segment(conn, source_id, segment)

        found = await asyncio.to_thread(_resolve)
        if found is None:
            raise HTTPException(status_code=404, detail={"code": "segment_not_found", "error": "chapter not found"})
        seg_index = found[0]
    items = await asyncio.to_thread(
        repo.list_comments, engine, user.user_id,
        kind=kind, source_id=source_id, segment_index=seg_index, limit=limit,
    )
    return {"comments": items}


@router.post("/comments", status_code=status.HTTP_201_CREATED)
async def create_comment(body: CommentCreate, user: CurrentUser) -> dict[str, Any]:
    try:
        created = await asyncio.to_thread(
            repo.create_comment, get_engine(), user.user_id,
            content=body.content, title=body.title, kind=body.kind,
            from_paragraph_id=body.from_paragraph_id, to_paragraph_id=body.to_paragraph_id,
            source_id=body.source_id, segment_index=body.segment_index, quote=body.quote,
            created_by="user",
        )
    except repo.CommentError as err:
        raise _fail(err) from err
    comment = await asyncio.to_thread(repo.get_comment, get_engine(), user.user_id, created["id"])
    return comment or created


@router.get("/comments/{comment_id}")
async def get_comment(comment_id: str, user: CurrentUser) -> dict[str, Any]:
    comment = await asyncio.to_thread(repo.get_comment, get_engine(), user.user_id, comment_id)
    if comment is None:
        raise HTTPException(status_code=404, detail={"code": "not_found", "error": "comment not found"})
    return comment


@router.patch("/comments/{comment_id}")
async def update_comment(comment_id: str, body: CommentUpdate, user: CurrentUser) -> dict[str, Any]:
    """Only the fields sent are changed. Paragraphs: send both ids, or remove_paragraphs=true."""
    sent = body.model_fields_set
    kwargs: dict[str, Any] = {}
    for field in ("title", "content", "status"):
        if field in sent:
            kwargs[field] = getattr(body, field)
    if body.remove_paragraphs:
        kwargs["paragraphs"] = None
    elif "from_paragraph_id" in sent or "to_paragraph_id" in sent:
        start = body.from_paragraph_id or body.to_paragraph_id
        kwargs["paragraphs"] = (start, body.to_paragraph_id or start)
    try:
        result = await asyncio.to_thread(
            repo.update_comment, get_engine(), user.user_id, comment_id,
            expected_version=body.expected_version, changed_by="user", **kwargs,
        )
    except repo.CommentError as err:
        raise _fail(err) from err
    if not result.get("ok"):
        raise _fail(result)
    comment = await asyncio.to_thread(repo.get_comment, get_engine(), user.user_id, comment_id)
    return comment or result


@router.delete("/comments/{comment_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_comment(comment_id: str, user: CurrentUser) -> Response:
    result = await asyncio.to_thread(repo.delete_comment, get_engine(), user.user_id, comment_id)
    if not result.get("ok"):
        raise _fail(result)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


class ProtocolAppend(BaseModel):
    source_id: str
    segment: str = Field(..., description="segment_index or segment_slug")
    content: str = Field(..., min_length=1)
    entry_type: str = "note"
    from_paragraph_id: str | None = None
    to_paragraph_id: str | None = None


def _segment_index(source_id: str, segment: str) -> int:
    with get_engine().connect() as conn:
        found = repo.resolve_segment(conn, source_id, segment)
    if found is None:
        raise repo.CommentError("segment_not_found", "chapter or lecture not found")
    return found[0]


@router.get("/protocol")
async def get_protocol(user: CurrentUser, source_id: str, segment: str) -> dict[str, Any]:
    try:
        seg = await asyncio.to_thread(_segment_index, source_id, segment)
    except repo.CommentError as err:
        raise _fail(err) from err
    entries = await asyncio.to_thread(repo.list_protocol, get_engine(), user.user_id, source_id, seg)
    return {"source_id": source_id, "segment_index": seg, "entries": entries}


@router.post("/protocol", status_code=status.HTTP_201_CREATED)
async def append_protocol(body: ProtocolAppend, user: CurrentUser) -> dict[str, Any]:
    try:
        seg = await asyncio.to_thread(_segment_index, body.source_id, body.segment)
        start = body.from_paragraph_id or body.to_paragraph_id
        return await asyncio.to_thread(
            repo.append_protocol, get_engine(), user.user_id,
            source_id=body.source_id, segment_index=seg, entry_type=body.entry_type,
            content=body.content, from_paragraph_id=start,
            to_paragraph_id=body.to_paragraph_id or start,
        )
    except repo.CommentError as err:
        raise _fail(err) from err


class HandoffCreate(BaseModel):
    from_paragraph_id: str | None = None
    to_paragraph_id: str | None = None
    comment_id: str | None = None
    marked_text: str | None = Field(None, max_length=4000)
    user_question: str | None = Field(None, max_length=4000)
    return_url: str | None = None


@router.post("/handoffs", status_code=status.HTTP_201_CREATED)
async def create_handoff(body: HandoffCreate, user: CurrentUser) -> dict[str, Any]:
    """Context for "Philo fragen" / "Mit Philo bearbeiten"; Claude reads it with get_handoff."""
    start = body.from_paragraph_id or body.to_paragraph_id
    try:
        return await asyncio.to_thread(
            repo.create_handoff, get_engine(), user.user_id,
            from_paragraph_id=start, to_paragraph_id=body.to_paragraph_id or start,
            comment_id=body.comment_id, marked_text=body.marked_text,
            user_question=body.user_question, return_url=body.return_url,
        )
    except repo.CommentError as err:
        raise _fail(err) from err
