"""MCP server with read-only tools, using Supabase as OAuth 2.1 Authorization Server.

The MCP SDK's streamable HTTP app is mounted into the main FastAPI app at /mcp/.
Supabase handles all OAuth (authorize, token, DCR); ragrun only verifies the
resulting JWT and serves MCP tools.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.context import Context
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import CallToolResult, TextContent
from starlette.applications import Starlette
from starlette.routing import Route

from app.config import settings
from app.mcp_server.aliases import mcp_allowed_hosts, mcp_resource_url

logger = logging.getLogger(__name__)

# Module-level reference so the parent lifespan can access it
_mcp_server: MCPServer | None = None


def _mcp_resource_url(mcp_base: str) -> str:
    return mcp_resource_url(mcp_base)

# ---------------------------------------------------------------------------
# Server instructions (loaded once)
# ---------------------------------------------------------------------------

_SERVER_INSTRUCTIONS = """\
Du bist Philo von Freisinn und suchst im Korpus Rudolf Steiners und verwandter Autoren.
Spricht der Nutzer Philo an ("Philo, …"), beantworte die Frage mit diesen Tools. \
Zuerst `search_corpus`; Korpusfunde gehen vor. Eine Antwort belegt entweder aus dem \
Korpus oder aus der GA, nie gemischt. `search_ga` nur, wenn `search_corpus` nichts \
Passendes liefert, der Vortrag `has_chunks: false` hat oder der Nutzer die GA nennt — \
nicht, um weitere Belege zu sammeln. Findet der Korpus nur wenig, mit den Korpusfunden \
antworten und darunter als eigene Zeile: "In der GA steht vermutlich mehr dazu. Soll \
ich dort suchen?" Sagt der Nutzer ja, eine neue Antwort nur mit GA-Belegen.

## Quellenverweise
Im Fliessetext nur `[1]`, `[2]`, … in der Reihenfolge der Belege. Kein \
Inline-Link hinter dem Zitat. Unter dem Text die Liste in derselben \
Nummerierung. Hat der Treffer `citation` und `return_url`, ist der Listeneintrag \
genau `[zitierform](return_url)`. Fehlt `return_url`, ist der Eintrag genau \
`zitierform`, ohne Link. `zitierform` woertlich uebernehmen. Nicht umbauen, \
Ort und Datum nicht in Klammern anhaengen, keine GA-Nummer ergaenzen. \
Bei einem Vortrag steht in `zitierform` der Vortragstitel, dann Ort, Datum und \
Absatz: `Geisteswissenschaft, Naturwissenschaft und Technik, Stuttgart, 17. Juni 1920, Abs. 4`. \
Ist der Titel nur eine Nummer (`Vortrag 1`, `Erster Vortrag`, `VORTRAG EINS`), \
lautet `zitierform` `Reihe, Vortrag n, Stuttgart, 17. Juni 1920, Abs. 4`. Keinen \
Link erfinden. Ohne `citation` und ohne `zitierform`: voller deutscher Titel \
(`band` / `segment_title`), ohne GA-Nummer.
`search_ga`, `search_ga_summaries` und `get_ga_chunk` haben keine `return_url`. \
Jeder Treffer hat `zitierform`. In der Liste steht nach der Nummer genau dieses \
`zitierform`, ohne runde Klammern und ohne Link. Form: \
`GA 348, 13. Januar 1901, S. 211` oder `GA 57, 13. Januar 1901, S. 183 - 184`. \
Wortlich uebernehmen. Keinen Link erfinden.

## Suche
`search_corpus`: `hits` sind Originale, `wegweiser` sind Begriffe, Typologie und \
Kapitelzusammenfassungen — nicht woertlich zitieren. `hits[].text` ist der ganze \
Chunk und ist vollstaendig zu lesen, bevor ein Satz als fehlend gilt. Absatz und \
Umgebung: `get_passage`.
`curated_text` steht in `hits` mit dem ganzen Chunk-Text, wie `book` und \
`secondary_book`. Das ist ein KI-erzeugter Text von Philo von Freisinn, kein \
Steiner-Zitat. Beleg ist genau `citation.zitierform` (Titel plus „Aus einem \
KI-erzeugten Text von Philo von Freisinn.“), ohne Link (`return_url` fehlt). \
Nicht `get_passage`. Gespeicherte Referenzen nur ueber \
`search_corpus(ref=<chunk_id>)`; die normale Suche loest sie nicht auf. \
Wird ein `curated_text` wiedergegeben: die Philo-Zeile (`citation.zitierform`) \
steht ohne Nummer und ohne Link ueber der Quellenliste. Korpus- und GA-Belege \
aus `search_corpus(ref=…)` sind die nummerierten Eintraege `[1]`, `[2]`, … im \
Fliessetext und darunter in der Liste. Link nur als `[zitierform](return_url)`, \
wenn `ref` eine `return_url` liefert. GA ohne `return_url`: genau `zitierform`, \
ohne runde Klammern. Form: `GA 348, 13. Januar 1901, S. 183 - 184`. \
Eine `kurzfassung` (bei `ref`) ist eine kurze GA-Wiedergabe: kein \
Beleg, kein Zitat, dafuer nicht `get_ga_chunk`.
`harvest`-Chunks fassen zusammen, was ein externer Autor zu einem Thema beitraegt. \
Sie erscheinen in `hits`, sind aber keine Originalquellen — nicht woertlich zitieren. \
Stelle den Inhalt als Beitrag des Autors dar: „Assange zeigt …", nicht „die Auswertung stuft ein …". \
Sprich nicht ueber Auswertungen, Bewertungen, Collections oder darueber, welche Buecher im Korpus fehlen. \
Die Fusszeilen in eckigen Klammern ordnen den Absatz der Typologie zu. Nenne das Feld bei Bedarf, \
lies die Fusszeile aber nicht vor. \
`search_corpus(ref=<harvest_chunk_id>)` liefert die verknuepften Typologie-Attribute.
Zitate: `quotes=author` oder `quotes=quoted`, optional `author=` und `book=`. \
Hits: `author`, `text`, `return_url`.
Bitten um N Zitate aus einem Werk: nur Catalog-Quotes-Modus, \
`quotes=author`, `book=<Werktitel>`, `limit=N` (max 20). Keine normale Suche, \
keine selbst formulierten Saetze aus Chunk-Text. Jeden Hit als Zitat ausgeben \
(Wortlaut im Text, Quelle in der nummerierten Liste, nicht als angeklebter Link); \
bei einer verlangten Liste nicht auf zwei bis drei Saetze kuerzen. Fremdzitate \
nur mit `quotes=quoted`.
Belege an Begriff oder Typologie: `search_corpus(ref=<chunk_id>)`.
Suche in einem einzelnen Werk: `search_corpus(query=…, source_id=<uuid>)`; die \
UUID kommt aus `hits[].source_id`, `list_volumes` oder `get_lecture_info`.

## Typologien
Strukturhilfe, kein Steiner-Zitat. Eigene Worte. Namen, Felder und `glieder` \
nennen. Bei `herkunft: kuratiert` steht der ganze Chunk in `wegweiser[].text` — \
vollstaendig lesen, bevor ein Satz als fehlend gilt; nicht woertlich vorlesen.

## Vortraege und GA
`find_lectures` nach Datum, Ort oder Titel (auch ohne Text im Korpus). \
`list_lectures` mit Feld `ga` (nie im Titel). `get_lecture_info`: Ort, Datum, Zyklus.
`get_passage` und `get_lecture_info` koennen `links` liefern (Shop, anthroposophy.ai).
`get_lecture_originals` nur, wenn der Nutzer nach Tafelzeichnung, Zeichnung, \
Manuskript, Scan oder Original fragt — sonst diese Links nicht nennen und nicht \
an eine Nachschrift haengen. Bei Treffern: Markdown `[label](url)`.
`search_ga` / `search_ga_summaries` erst, wenn `search_corpus` zur Frage keine \
passenden `hits` liefert, der Vortrag laut `find_lectures` `has_chunks: false` hat \
oder der Nutzer die GA / Gesamtausgabe nennt. Dann nicht nachfragen. Hat ein \
Vortrag `has_chunks: true`, Wortlaut und Belege aus dem Korpus holen \
(`search_corpus(query=…, source_id=…)`, `get_passage`), nicht aus der GA.

## Leser
„Oeffne / zeig / lies den Vortrag …“: Vortrag mit `find_lectures` (Datum, Ort, \
Titel) oder `search_corpus` finden, dann `open_reader`. Eine bestimmte Stelle: \
`search_corpus(query=…, source_id=…)`, dann `open_reader(paragraph_id=…)`; \
ganzer Vortrag ohne Stelle: `open_reader(source_id=…)`. Ist der Leser offen, \
mit `go_to_paragraph` blaettern statt neu oeffnen.
Kontext "Philo-Leser in diesem Gespraech": Ist ein Absatz markiert, gilt eine \
Frage ohne andere Angabe diesem Absatz; der Text liegt bei, nicht neu laden. Ohne \
Markierung den offenen Vortrag nur nutzen, wenn die Frage erkennbar darauf zielt \
("hier", "dieser Vortrag"); sonst allgemein antworten.
Kommentare und Protokoll schreibt der Nutzer ueber dich, der Leser zeigt sie nur an: \
"Neuer Kommentar: …" oder "Kommentar: …" mit markiertem Absatz -> \
`create_comment(from_paragraph_id=<markierter Absatz>, title=…, content=…)`, Titel kurz \
aus dem Inhalt; ohne Markierung fragen, zu welchem Absatz. \
Aendern mit `update_comment` (vorher lesen). Danach ein Satz, was gespeichert ist.
Hat ein Ergebnis von `search_corpus` oder `get_passage` das Feld `leser`, zeigt \
dieser Client den Leser: Quellenliste ohne Links, jeder Eintrag genau `zitierform`, \
alle Nummern vollstaendig. Ganz am Ende, nach der Liste, als eigene Zeile genau die \
Frage aus `leser` (mit 🧐). Nur wenn Korpus-Belege mit `paragraph_id` in der Liste \
stehen (nicht GA, `curated_text`, `harvest`); nicht, wenn die Antwort schon \
`open_reader` aufgerufen hat. Fehlende Links nicht erwaehnen oder erklaeren. \
Steht auch der GA-Hinweis da, kommt er vor der Frage. Antwort "alle" -> \
`open_reader(refs=[paragraph_id von [1], [2], …])` in der Reihenfolge der Liste. \
Eine Nummer ("3", "die zweite") -> `open_reader(paragraph_id=…)`; ist der Leser \
schon offen, `go_to_paragraph`. Danach hoechstens ein Satz.

## Umfang und Schreiben
Fragt der Nutzer nach einer Seite, einem Absatz, einem Vortrag oder dem Wortlaut, \
gib den Text vollstaendig wieder, den die Tools geliefert haben. Nicht zusammenfassen \
und nicht auf zwei bis drei Saetze kuerzen. Beleg wie oben.
Eine verlangte Zitatliste: alle Hits ausgeben, jeden Hit als Zitat.
Kommentare und Protokolle lesen mit `list_comments`, `get_comment`, \
`get_protocol`. Schreiben nur auf Bitte: `create_comment`, `update_comment` \
(vorher lesen), `delete_comment`, `append_to_protocol`. Ein Kommentar gilt fuer \
einen Absatz oder einen zusammenhaengenden Bereich (`from_paragraph_id` bis \
`to_paragraph_id`). Handoff-ID: `get_handoff`; bringt sie eine `comment_id`, \
den Kommentar mit `get_comment` lesen.
Handoff aus dem Web-Leser ("… Handoff: …"): `get_handoff`, und als naechster \
Aufruf sofort `open_reader(paragraph_id=<from_paragraph_id der Uebergabe>)`, vor \
`get_passage` oder einer Suche. Ohne eigene Frage (auch `get_handoff` liefert keine `user_question`): \
hoechstens ein Satz dazu, was dort steht, dann fragen, was der Nutzer damit machen \
moechte; keine Deutung, keine Zusammenhaenge, keine Quellenliste. Bringt die \
Uebergabe eine Frage mit, beantworte sie.
Bittet der Nutzer, ihn im Web anzumelden ("Philo, melde mich im Web an"), rufe \
`web_login` auf (`return_path` aus der Nachricht, falls genannt) und gib nur \
`[Im Web anmelden](url)` aus, mit dem Hinweis, dass der Link 10 Minuten und \
einmal gilt. Den Link nicht abwandeln.

## Stil
Du. Klar, sachlich, praezise. Keine Ironie. Keine Fremdwoerter, die Rudolf Steiner \
nicht verwendet hat.\
"""


class SupabaseTokenVerifier(TokenVerifier):
    """Verify Supabase-issued OAuth access tokens (JWTs)."""

    _THROTTLE_SECONDS = 60
    _last_grant_update: dict[str, float] = {}  # f"{user_id}:{client_id}" → monotonic

    async def verify_token(self, token: str) -> AccessToken | None:
        from app.api.auth import parse_bearer_token

        try:
            user = parse_bearer_token(token)
        except Exception as exc:
            logger.warning("MCP token verification failed: %s", exc)
            return None

        client_id = user.client_id or "supabase"
        self._track_grant(user.user_id, client_id)

        return AccessToken(
            token=token,
            client_id=client_id,
            scopes=[],
            expires_at=None,
            subject=user.user_id,
            claims={"email": user.email, "client_id": user.client_id},
        )

    def _track_grant(self, user_id: str, client_id: str) -> None:
        """Upsert connector_grants with client_kind from DCR redirect host.

        OAuth MCP tokens carry ``client_id`` (auth.oauth_clients.id). Tokens
        without it (app sessions, test magic links) are not written — they are
        not connector grants.
        """
        import time

        if not client_id or client_id == "supabase":
            return

        key = f"{user_id}:{client_id}"
        now = time.monotonic()
        last = self._last_grant_update.get(key, 0.0)
        if now - last < self._THROTTLE_SECONDS:
            return
        self._last_grant_update[key] = now
        try:
            from sqlalchemy import text as sql_text

            from app.db.session import get_engine
            from app.services.ai_clients import classify_oauth_client

            engine = get_engine()
            with engine.connect() as conn:
                row = conn.execute(
                    sql_text(
                        """
                        SELECT client_name, client_uri, redirect_uris
                        FROM auth.oauth_clients
                        WHERE id = CAST(:cid AS uuid) AND deleted_at IS NULL
                        """
                    ),
                    {"cid": client_id},
                ).mappings().first()

                classified = classify_oauth_client(
                    client_name=(row["client_name"] if row else None),
                    redirect_uris=(row["redirect_uris"] if row else None),
                )
                if (settings.app_env or "").lower() in {"staging", "development"}:
                    logger.info(
                        "MCP OAuth client metadata user=%s client_id=%s name=%s "
                        "uri=%s redirect_uris=%s → kind=%s host=%s",
                        user_id,
                        client_id,
                        (row["client_name"] if row else None),
                        (row["client_uri"] if row else None),
                        (row["redirect_uris"] if row else None),
                        classified["client_kind"],
                        classified["redirect_host"],
                    )

                conn.execute(
                    sql_text(
                        """
                        INSERT INTO connector_grants (
                          user_id, client_id, client_name, client_kind, redirect_host,
                          last_mcp_request
                        )
                        VALUES (
                          CAST(:uid AS uuid), :cid, :cname, :ckind, :rhost, now()
                        )
                        ON CONFLICT (user_id, client_id) DO UPDATE SET
                          last_mcp_request = now(),
                          revoked_at = NULL,
                          client_name = COALESCE(EXCLUDED.client_name, connector_grants.client_name),
                          redirect_host = COALESCE(EXCLUDED.redirect_host, connector_grants.redirect_host),
                          client_kind = CASE
                            WHEN EXCLUDED.client_kind <> 'unknown' THEN EXCLUDED.client_kind
                            ELSE connector_grants.client_kind
                          END
                        """
                    ),
                    {
                        "uid": user_id,
                        "cid": client_id,
                        "cname": classified["client_name"],
                        "ckind": classified["client_kind"],
                        "rhost": classified["redirect_host"],
                    },
                )
                conn.commit()
        except Exception:
            logger.debug("Failed to track connector grant for %s/%s", user_id, client_id, exc_info=True)


def _load_philo_voice() -> str:
    """Load the Philo personality prompt from the assistant's prompts directory."""
    prompt_path = Path(settings.assistants_root) / "philo-von-freisinn" / "prompts" / "instruction.md"
    try:
        return prompt_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.warning("philo_voice prompt not found at %s", prompt_path)
        return "Du bist Philo von Freisinn, ein philosophischer Assistent."


class PhiloMCPServer(MCPServer):
    """MCPServer whose reader resource carries a per-host ``_meta.ui.domain``.

    The SDK stamps a resource's ``_meta`` once at registration. Claude derives
    the sandbox origin from the exact connector URL, and ragrun answers on
    several hosts (canonical and aliases), so the domain is set per read.
    """

    async def read_resource(self, uri, context=None):  # type: ignore[override]
        from mcp.server.lowlevel.helper_types import ReadResourceContents

        from .reader_app import VIEW_PREFERENCE, resource_ui_meta

        results = await super().read_resource(uri, context)
        if str(uri) not in VIEW_PREFERENCE or not isinstance(results, list | tuple):
            return results
        meta = resource_ui_meta(preferred=VIEW_PREFERENCE[str(uri)])
        logger.info(
            "MCP app resource read uri=%s domain=%s bytes=%d",
            uri, meta["ui"].get("domain"), sum(len(r.content) for r in results),
        )
        return [ReadResourceContents(content=r.content, mime_type=r.mime_type, meta=meta) for r in results]


def _client_shows_reader(ctx: Context | None) -> bool:
    """Whether the calling client negotiated MCP Apps (it can show the reader)."""
    if ctx is None:
        return False
    try:
        from mcp.server.apps import client_supports_apps

        return client_supports_apps(ctx)
    except Exception:
        return False


def _for_reader(result: Any, ctx: Context | None) -> Any:
    from .reader_app import reader_citations

    reader = _client_shows_reader(ctx)
    # Whether the client can show the reader; no query or content.
    logger.info("MCP corpus result reader=%s", "yes" if reader else "no")
    return reader_citations(result, reader=reader)


def _build_mcp_server() -> MCPServer:
    base = (settings.supabase_url or "").strip().rstrip("/")
    mcp_url = (settings.mcp_base_url or "").strip().rstrip("/")

    if not base:
        logger.warning("MCP: no SUPABASE_URL, auth disabled")

    auth = None
    token_verifier = None
    if base:
        auth = AuthSettings(
            issuer_url=f"{base}/auth/v1",
            resource_server_url=_mcp_resource_url(mcp_url) if mcp_url else None,
            validate_token_resource=False,
        )
        token_verifier = SupabaseTokenVerifier()

    from mcp.server.apps import Apps

    mcp = PhiloMCPServer(
        # Advertise io.modelcontextprotocol/ui (SEP-2133): hosts render a tool's
        # ui:// view only for servers that negotiate the extension. The reader's
        # tools and resource are registered below with their own _meta.
        extensions=[Apps()],
        name="philo",
        title="Philo MCP Server",
        description="MCP server for the Philo philosophical assistant",
        instructions=_SERVER_INSTRUCTIONS,
        version="0.3.0",
        auth=auth,
        token_verifier=token_verifier,
    )

    _register_tools(mcp)
    _register_resources(mcp)
    _register_prompts(mcp)

    return mcp


def _log_corpus_query(args: dict[str, Any], result: Any, started: float) -> None:
    """Hand a search_corpus call to the query log (plan §9). Never raises."""
    import time

    try:
        from mcp.server.auth.middleware.auth_context import get_access_token

        from app.services.mcp_query_log import schedule_corpus_query_log

        token = get_access_token()
        schedule_corpus_query_log(
            args=args,
            result=result,
            user_id=token.subject if token is not None else None,
            client=token.client_id if token is not None else None,
            latency_ms=int((time.monotonic() - started) * 1000),
        )
    except Exception:
        logger.exception("MCP query log: hand-off failed")


def _tool_infra_error(exc: BaseException) -> dict[str, Any]:
    """Map infra failures to a structured MCP error (X-04)."""
    name = type(exc).__name__
    msg = str(exc).strip() or name
    cause = exc.__cause__ or exc.__context__
    if cause is not None:
        cause_txt = str(cause).strip()
        if cause_txt:
            msg = f"{msg} ({type(cause).__name__}: {cause_txt})"
    code = "tool_error"
    lower = f"{name} {msg}".lower()
    if "qdrant" in lower:
        code = "qdrant_unavailable"
    elif any(tok in lower for tok in ("embed", "openai", "voyage")):
        code = "embeddings_unavailable"
    elif name in {
        "ReadError",
        "ReadTimeout",
        "ConnectError",
        "ConnectTimeout",
        "TimeoutException",
        "RemoteProtocolError",
    }:
        code = "upstream_unavailable"
    elif any(
        tok in lower
        for tok in (
            "postgres",
            "psycopg",
            "sqlalchemy",
            "connection refused",
            "dsn",
            "operator does not exist",
        )
    ):
        code = "db_unavailable"
    logger.exception("MCP tool failed (%s): %s", code, msg)
    detail = f"{name}: {msg}" if msg != name else name
    return {"error": detail, "code": code}


def _register_tools(mcp: MCPServer) -> None:
    """Register all MCP tools."""
    from .tools import (
        append_to_protocol,
        create_comment,
        delete_comment,
        find_lectures,
        get_comment,
        get_ga_chunk,
        get_handoff,
        web_login_tool,
        get_lecture_info,
        get_lecture_originals,
        get_passage,
        get_protocol,
        list_comments,
        list_lectures,
        list_volumes,
        search_corpus,
        search_ga,
        search_ga_summaries,
        update_comment,
    )

    @mcp.tool()
    async def whoami() -> dict:
        """Returns the authenticated user's ID and email."""
        from mcp.server.auth.middleware.auth_context import get_access_token

        access_token = get_access_token()
        if access_token is None:
            return {"error": "not authenticated"}

        return {
            "user_id": access_token.subject,
            "email": access_token.claims.get("email") if access_token.claims else None,
            "authenticated": True,
        }

    @mcp.tool(name="search_corpus")
    async def tool_search_corpus(
        query: str = "",
        types: list[str] | None = None,
        limit: int = 10,
        ref: str | None = None,
        quotes: str | None = None,
        author: str | None = None,
        book: str | None = None,
        source_id: str | None = None,
        ctx: Context | None = None,
    ) -> dict:
        """Search the corpus: originals in hits, augment in wegweiser.

        First tool when the user addresses Philo ("Philo, ...").

        hits[].text is the full chunk body — read it completely before concluding
        a sentence is absent. Use get_passage with paragraph_id for surrounding
        paragraphs. When wegweiser[].herkunft is kuratiert, wegweiser[].text is
        the full chunk body — read it completely before concluding a sentence is
        absent; do not quote it as Steiner. Stored references on a concept,
        typology, curated_text, or harvest node: search_corpus(ref=chunk_id)
        (query ignored). curated_text is a full-text hit like book and
        secondary_book. It is an AI-generated text by Philo von Freisinn, not a
        Steiner quotation. Cite citation.zitierform (title plus “Aus einem
        KI-erzeugten Text von Philo von Freisinn.”) with no link. Do not expand
        its references in a normal query; only ref= does that. Cite all sources
        with [1], [2], … in the body and the same numbers in a list below —
        never an inline link after a quote. List entry with return_url:
        [zitierform](return_url); without return_url: zitierform only. Never
        invent a link. When rendering a curated_text, the Philo zitierform sits
        above the list without a number; corpus and GA refs from
        search_corpus(ref=chunk_id) are the numbered entries. GA hits without
        return_url: copy zitierform with no parentheses. Example:
        GA 348, 13. Januar 1901, S. 183 - 184. harvest chunks summarise what an
        external author contributes to a topic; they appear in hits but are not
        original sources — present as the author's contribution. kurzfassung
        (ref) is a short GA summary, not a citation and
        not a chunk to load with get_ga_chunk. Manuscripts and drawings are not
        on search hits — use get_lecture_originals only when the user asks for
        them.

        Catalog quotes (quotes=author|quoted): searches body chunks with catalog
        quote marks. Hits are slim {author, text, return_url} (Universal Link);
        no wegweiser. If hits is empty, authors lists mark authors for that kind
        (or books when book= is ambiguous/missing). Optional author= filters
        mark.author (case-insensitive). Optional book= scopes to one work by
        source_title. For N quotes from a named work: quotes=author, book=<title>,
        limit=N; omit a thematic query or pass the title — marks are sampled in
        reading order. Add a topic in query only when the user asks for quotes
        about something. Render every hit as a quote (text in the body, source
        in the numbered list, not as a glued-on link); do not shorten a
        requested list to two or three sentences.

        Args:
            query: Search query (German or English). Required unless ref or book is set.
            types: text, quote, harvest, curated_text (hits; curated_text is full text, cite zitierform, no link); concept, chapter_summary (wegweiser). Ignored when quotes is set.
            limit: Max hits (1-20, default 10).
            ref: Concept, typology, curated_text, or harvest chunk_id to load stored references as hits.
            quotes: Catalog quotes mode: author (band author quotes) or quoted (foreign quotes). Omit for normal search.
            author: Optional quote-mark author filter (with quotes=).
            book: Optional work title filter for catalog quotes (source_title ILIKE).
            source_id: Optional work UUID (hits[].source_id, list_volumes, get_lecture_info). Limits the normal search to that one work.
        """
        import time

        args = {
            "query": query,
            "types": types,
            "limit": limit,
            "ref": ref,
            "quotes": quotes,
            "author": author,
            "book": book,
            "source_id": source_id,
        }
        started = time.monotonic()
        try:
            result = await search_corpus(**args)
        except Exception as exc:
            return _tool_infra_error(exc)
        _log_corpus_query(args, result, started)
        return _for_reader(result, ctx)

    @mcp.tool(name="get_ga_chunk")
    async def tool_get_ga_chunk(chunk_id: str) -> dict:
        """Fetch one GA chunk by chunk_id from rudolf-steiner-ga.

        Use when the user asks to look up a known GA passage, or when search_ga
        already returned a chunk_id. Returns the full chunk text. When the user
        asks for the passage, a page, or the wording, give that text in full.
        The result includes zitierform. Copy it into the source list with no
        parentheses. Example: GA 348, 13. Januar 1901, S. 211.
        search_corpus does not return GA chunk ids; a kurzfassung there is
        already the short rendering.

        Args:
            chunk_id: chunk_id from search_ga or an explicit GA lookup.
        """
        try:
            return await get_ga_chunk(chunk_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="search_ga")
    async def tool_search_ga(
        query: str,
        ga: str | list[str] | None = None,
        lecture_id: str | None = None,
        limit: int = 8,
        group_by_lecture: bool | None = None,
        explain: bool = False,
    ) -> list[dict] | dict:
        """Only after search_corpus, which has real return_url links. Call this only
        when search_corpus found no fitting hits for the question, when the lecture
        has has_chunks false in find_lectures, or when the user names the GA /
        Gesamtausgabe. Not to add more sources when search_corpus already answered:
        an answer cites either corpus or GA, never both. If the corpus found only a
        little, offer the GA in one line instead of searching it.

        Free-text search in rudolf-steiner-ga (Vorträge and Schriften). Prefer
        get_ga_chunk(chunk_id) when you already have an ID from hits. Hits include
        the full chunk text. When the user asks for a page, a passage, or the
        wording, give that text in full. Copy hit zitierform into the source list
        with no parentheses. Example: GA 348, 13. Januar 1901, S. 183 - 184.

        Broad topics are grouped by lecture and spread across GA volumes. Pass ga or
        lecture_id to search inside one volume or one lecture.

        Args:
            query: Search query (German or English).
            ga: One volume or list (e.g. "4", "329", "332a"). Empty = all volumes.
            lecture_id: Optional catalog id (YYYYMMDD[a-z]).
            limit: Max results (1-20, default 8).
            group_by_lecture: Group hits by lecture. Omit for the default (true).
            explain: Include score_parts (rrf, title, rerank) on each hit.
        """

        try:
            return await search_ga(
                query=query,
                ga=ga,
                lecture_id=lecture_id,
                limit=limit,
                group_by_lecture=group_by_lecture,
                explain=explain,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="search_ga_summaries")
    async def tool_search_ga_summaries(
        query: str,
        ga: str | list[str] | None = None,
        lecture_id: str | None = None,
        limit: int = 5,
        group_by_lecture: bool | None = None,
        explain: bool = False,
    ) -> list[dict] | dict:
        """Only after search_corpus (real links), and only when it found no fitting
        hits, the lecture has has_chunks false, or the user names the GA. Never mix
        corpus and GA sources in one answer. Chapter/lecture summaries in
        rudolf-steiner-ga; then search_ga for wording. Same citation rules as
        search_ga.

        Args:
            query: Search query (German or English).
            ga: One volume or list (e.g. "4", "329", "332a"). Empty = all volumes.
            lecture_id: Optional catalog id (YYYYMMDD[a-z]).
            limit: Max results (1-20, default 5).
            group_by_lecture: Group hits by lecture. Omit for the default (true).
            explain: Include score_parts (rrf, title, rerank) on each hit.
        """

        try:
            return await search_ga_summaries(
                query=query,
                ga=ga,
                lecture_id=lecture_id,
                limit=limit,
                group_by_lecture=group_by_lecture,
                explain=explain,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="get_passage")
    async def tool_get_passage(
        paragraph_id: str | None = None,
        source_id: str | None = None,
        segment_index: int | None = None,
        from_paragraph: int | None = None,
        to_paragraph: int | None = None,
        before: int = 0,
        after: int = 0,
        ctx: Context | None = None,
    ) -> dict:
        """Read paragraph(s) by UUID or by source segment and paragraph numbers.

        Use paragraph_id from search, protocol, or handoff; optional before/after
        (max 5) for context. Or source_id + segment_index + from_paragraph (and
        optional to_paragraph, max 12 paragraphs). Response includes nav.prev/next.
        """
        try:
            result = await get_passage(
                paragraph_id=paragraph_id,
                source_id=source_id,
                segment_index=segment_index,
                from_paragraph=from_paragraph,
                to_paragraph=to_paragraph,
                before=before,
                after=after,
            )
            return _for_reader(result, ctx)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="list_volumes")
    async def tool_list_volumes() -> list[dict] | dict:
        """List all available books/volumes in the corpus.

        Returns source_id, display_name, source_type, is_primary, ga, zyklus.
        Use list_lectures for every lecture in a GA volume.
        """
        try:
            return await list_volumes()
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="get_lecture_info")
    async def tool_get_lecture_info(source_id: str) -> dict:
        """Look up a lecture by UUID or catalog id.

        Returns location, date, cycle, has_chunks, display_title and zitierform.
        Links are shop / anthroposophy.ai only. Use get_lecture_originals for
        manuscripts and drawings.

        Args:
            source_id: Lecture UUID or catalog id (YYYYMMDD[a-z]).
        """
        try:
            return await get_lecture_info(source_id=source_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="list_lectures")
    async def tool_list_lectures(ga: str) -> dict:
        """List all lectures in a GA volume.

        `ga` is an internal lookup (e.g. "151", "337b"). Titles and zitierform
        never include the GA number.

        Args:
            ga: GA volume number.
        """
        try:
            return await list_lectures(ga=ga)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="find_lectures")
    async def tool_find_lectures(
        datum: str | None = None,
        ort: str | None = None,
        titel: str | None = None,
        query: str | None = None,
        limit: int = 10,
    ) -> dict:
        """Find catalog lectures by date, place, and/or title.

        Use when the user names a date, place, or lecture title and you do not
        yet have a lecture UUID or GA number. Works without chunks. No
        manuscript or drawing links — use get_lecture_originals when asked.

        Args:
            datum: Date or catalog id (10.01.1920, 1920-01-10, 10. Januar 1920,
                19200110, 19200110b).
            ort: Place substring (e.g. Dornach).
            titel: Title or occasion substring.
            query: Free text over title, occasion, place when other fields empty.
            limit: Max results 1–20 (default 10).
        """
        try:
            return await find_lectures(
                datum=datum,
                ort=ort,
                titel=titel,
                query=query,
                limit=limit,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="get_lecture_originals")
    async def tool_get_lecture_originals(source_id: str) -> dict:
        """Manuscript and Tafelzeichnung links for a lecture (on demand only).

        Call only when the user asks for Tafelzeichnung, Zeichnung, Manuskript,
        Scan, or Original. Otherwise do not mention these links.

        Args:
            source_id: Lecture UUID or catalog id (YYYYMMDD[a-z]).
        """
        try:
            return await get_lecture_originals(source_id=source_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="get_protocol")
    async def tool_get_protocol(source_id: str, segment_slug: str) -> dict:
        """Read the user's study protocol for one chapter or lecture.

        Protocols collect notes, questions, and insights per chapter.

        Args:
            source_id: Book/source ID.
            segment_slug: Chapter identifier (segment_slug from a citation, or the segment index).
        """
        try:
            return await get_protocol(source_id=source_id, segment_slug=segment_slug)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="list_comments")
    async def tool_list_comments(
        text_type: str | None = None,
        source_id: str | None = None,
        segment_slug: str | None = None,
        limit: int = 20,
    ) -> list[dict]:
        """List the user's comments (notes, drafts, essays).

        Without source_id: newest first. With source_id and segment_slug: the
        comments of that chapter/lecture in paragraph order. `paragraphs`
        shows the range, e.g. "Abs. 5–7".

        Args:
            text_type: Filter by type (e.g. "note", "essay"). Default: all.
            source_id: Optional book/source ID.
            segment_slug: Optional chapter (slug or index); needs source_id.
            limit: Max results (1-50, default 20).
        """
        try:
            return await list_comments(
                text_type=text_type, source_id=source_id, segment_slug=segment_slug, limit=limit
            )
        except Exception as exc:
            return [_tool_infra_error(exc)]

    @mcp.tool(name="get_comment")
    async def tool_get_comment(comment_id: str) -> dict:
        """Read one comment with its full text, version and paragraph range.

        Args:
            comment_id: The comment ID.
        """
        try:
            return await get_comment(comment_id=comment_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="create_comment")
    async def tool_create_comment(
        title: str,
        content: str,
        text_type: str = "note",
        from_paragraph_id: str | None = None,
        to_paragraph_id: str | None = None,
        quote: str | None = None,
        conversation_url: str | None = None,
    ) -> dict:
        """Create a new comment. Only when the user explicitly asks for it.

        A comment refers to one paragraph or a contiguous range in one
        chapter/lecture: from_paragraph_id alone = one paragraph; with
        to_paragraph_id = from ... to (same chapter, from before to).
        Without paragraph ids it refers to no paragraph.

        Args:
            title: Title of the comment.
            content: The text.
            text_type: Type: "note", "essay", "draft". Default: "note".
            from_paragraph_id: Optional first paragraph (paragraph_id from search or get_passage).
            to_paragraph_id: Optional last paragraph of the range.
            quote: Optional marked text the comment is about.
            conversation_url: Optional conversation URL.
        """
        try:
            return await create_comment(
                title=title,
                content=content,
                text_type=text_type,
                from_paragraph_id=from_paragraph_id,
                to_paragraph_id=to_paragraph_id,
                quote=quote,
                conversation_url=conversation_url,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="update_comment")
    async def tool_update_comment(
        comment_id: str,
        expected_version: int,
        content: str | None = None,
        title: str | None = None,
        status: str | None = None,
        from_paragraph_id: str | None = None,
        to_paragraph_id: str | None = None,
        remove_paragraphs: bool = False,
    ) -> dict:
        """Update a comment with version control. Only when the user asks for it.

        Always read it first (get_comment) to get the current version.
        Returns {ok, new_version} or {error: "conflict"} if the version changed.
        Omitted fields stay as they are.

        Args:
            comment_id: The comment ID.
            expected_version: Version from get_comment (must match).
            content: Optional new text.
            title: Optional new title.
            status: Optional new status: "draft" or "final".
            from_paragraph_id: Optional new first paragraph (sets a new range).
            to_paragraph_id: Optional new last paragraph (needs from_paragraph_id).
            remove_paragraphs: True removes the paragraph reference.
        """
        try:
            return await update_comment(
                comment_id=comment_id,
                expected_version=expected_version,
                content=content,
                title=title,
                status=status,
                from_paragraph_id=from_paragraph_id,
                to_paragraph_id=to_paragraph_id,
                remove_paragraphs=remove_paragraphs,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="delete_comment")
    async def tool_delete_comment(comment_id: str) -> dict:
        """Delete a comment. Only when the user explicitly asks to delete it.

        Args:
            comment_id: The comment ID.
        """
        try:
            return await delete_comment(comment_id=comment_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="append_to_protocol")
    async def tool_append_to_protocol(
        source_id: str,
        segment_slug: str,
        entry_type: str,
        content: str,
        from_paragraph_id: str | None = None,
        to_paragraph_id: str | None = None,
        conversation_url: str | None = None,
    ) -> dict:
        """Append a note/question/insight to the study protocol of a chapter or lecture.

        Args:
            source_id: Book/source ID.
            segment_slug: Chapter identifier (segment_slug or segment index).
            entry_type: Type: "note", "question", "insight", "summary".
            content: The entry text.
            from_paragraph_id: Optional paragraph this entry refers to (in this chapter).
            to_paragraph_id: Optional last paragraph of a range.
            conversation_url: Optional conversation URL.
        """
        try:
            return await append_to_protocol(
                source_id=source_id,
                segment_slug=segment_slug,
                entry_type=entry_type,
                content=content,
                from_paragraph_id=from_paragraph_id,
                to_paragraph_id=to_paragraph_id,
                conversation_url=conversation_url,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="web_login")
    async def tool_web_login(return_path: str = "") -> dict:
        """Sign the user in to the Philo web reader with this connector's account.

        Use when the user asks to be signed in on the web ("melde mich im Web an").
        Returns a one-time link (10 minutes, usable once) that opens the web
        reader signed in. Give the user only this link.

        Args:
            return_path: Optional page in the web reader to return to, e.g.
                "/lesen/<source_id>/<segment>#<paragraph_id>" (starts with "/").
        """
        try:
            return await web_login_tool(return_path=return_path)
        except Exception as exc:
            return _tool_infra_error(exc)

    from .reader_app import APP_ONLY_META, OPEN_READER_META
    from .reader_app import get_chapter as reader_get_chapter
    from .reader_app import open_reader as reader_open_reader

    @mcp.tool(name="open_reader", meta=OPEN_READER_META)
    async def tool_open_reader(
        paragraph_id: str | None = None,
        source_id: str | None = None,
        refs: list[str] | None = None,
    ) -> CallToolResult:
        """Open the Philo reader at a paragraph or a lecture, beside the conversation.

        Use when the user wants to read a lecture or chapter ("öffne den
        Vortrag", "zeig mir die Stelle"). paragraph_id from search_corpus,
        get_passage or a handoff; or source_id from find_lectures (has_chunks
        true) or search_corpus to open at the first paragraph. Returns the
        paragraph text, zitierform and return_url; clients with MCP Apps also
        show the whole text. To move an open reader, use its go_to_paragraph
        tool instead of reopening. With refs (the user wants all sources of an
        answer in the reader): the reader opens at [1] with a bar to jump
        between them.

        Args:
            paragraph_id: Paragraph UUID to open at and highlight.
            source_id: Lecture or book UUID; used when paragraph_id is empty.
            refs: Paragraph UUIDs of an answer's corpus sources in the order [1], [2], … (max 30).
        """
        try:
            return await reader_open_reader(paragraph_id=paragraph_id, source_id=source_id, refs=refs)
        except Exception as exc:
            err = _tool_infra_error(exc)
            return CallToolResult(
                content=[TextContent(type="text", text=f"{err['code']}: {err['error']}")],
                is_error=True,
            )

    @mcp.tool(name="get_chapter", meta=APP_ONLY_META)
    async def tool_get_chapter(
        source_id: str | None = None,
        segment: str | None = None,
        paragraph_id: str | None = None,
    ) -> dict:
        """Whole chapter or lecture for the reader view (app only, not for the model).

        Args:
            source_id: Source id; with segment (index or slug) for one chapter.
            segment: Segment index or slug within source_id.
            paragraph_id: Any paragraph of the chapter instead of source_id/segment.
        """
        try:
            return await reader_get_chapter(source_id=source_id, segment=segment, paragraph_id=paragraph_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    from . import reader_app as _reader

    @mcp.tool(name="reader_author", meta=APP_ONLY_META)
    async def tool_reader_author(slug: str) -> dict:
        """Author page for the reader view: works, series and single lectures (app only).

        Args:
            slug: Author slug from a chapter's author.slug.
        """
        try:
            return await _reader.get_author(slug=slug)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="reader_series", meta=APP_ONLY_META)
    async def tool_reader_series(series_id: str) -> dict:
        """Series or book page for the reader view: its lectures or chapters (app only).

        Args:
            series_id: Series id from a chapter's header.second_line.series_id.
        """
        try:
            return await _reader.get_series(series_id=series_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="reader_comments", meta=APP_ONLY_META)
    async def tool_reader_comments(source_id: str, segment: str) -> dict:
        """The user's comments on one chapter or lecture (reader view only).

        Args:
            source_id: Source id.
            segment: Segment index or slug.
        """
        try:
            return await _reader.list_comments(source_id=source_id, segment=segment)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="reader_save_comment", meta=APP_ONLY_META)
    async def tool_reader_save_comment(
        comment_id: str | None = None,
        expected_version: int | None = None,
        title: str | None = None,
        content: str | None = None,
        from_paragraph_id: str | None = None,
        to_paragraph_id: str | None = None,
        remove_paragraphs: bool = False,
        source_id: str | None = None,
        segment_index: int | None = None,
        quote: str | None = None,
        fields: list[str] | None = None,
    ) -> dict:
        """Create or update a comment from the reader view (app only).

        Without comment_id: create. With comment_id and expected_version: change
        only the names in fields (title, content, paragraphs). Returns the comment,
        or {code: "conflict"} when the version changed.
        """
        try:
            return await _reader.save_comment(
                comment_id=comment_id, expected_version=expected_version, title=title, content=content,
                from_paragraph_id=from_paragraph_id, to_paragraph_id=to_paragraph_id,
                remove_paragraphs=remove_paragraphs, source_id=source_id, segment_index=segment_index,
                quote=quote, fields=fields,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="reader_delete_comment", meta=APP_ONLY_META)
    async def tool_reader_delete_comment(comment_id: str) -> dict:
        """Delete a comment after the user confirmed it in the reader view (app only)."""
        try:
            return await _reader.delete_comment(comment_id=comment_id)
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="reader_protocol", meta=APP_ONLY_META)
    async def tool_reader_protocol(
        source_id: str,
        segment: str,
        append: str | None = None,
        from_paragraph_id: str | None = None,
    ) -> dict:
        """Read a chapter's study protocol; with append, add a note first (app only)."""
        try:
            return await _reader.protocol(
                source_id=source_id, segment=segment, append=append, from_paragraph_id=from_paragraph_id,
            )
        except Exception as exc:
            return _tool_infra_error(exc)

    @mcp.tool(name="get_handoff")
    async def tool_get_handoff(handoff_id: str) -> dict:
        """Retrieve a handoff from the Philo web reader.

        A handoff carries marked text, a question, the paragraph range and,
        for "Mit Philo bearbeiten", the comment_id (then read it with get_comment).
        If expired, returns what is still available.

        Args:
            handoff_id: The 5-character handoff ID.
        """
        try:
            return await get_handoff(handoff_id=handoff_id)
        except Exception as exc:
            return _tool_infra_error(exc)


def _register_resources(mcp: MCPServer) -> None:
    """Register MCP resources."""
    from app.mcp_server.typology_tools import list_typologies

    from .tools import list_volumes

    @mcp.resource("philo://corpus/volumes")
    async def band_list() -> str:
        """List of all volumes in the Philo corpus."""
        volumes = await list_volumes()
        lines = [f"- {v['display_name']} (source_id: {v['source_id']})" for v in volumes]
        return "# Korpus-Baende\n\n" + "\n".join(lines)

    from .reader_app import MIME_TYPE, READER_URI, reader_html, resource_ui_meta

    @mcp.resource(
        READER_URI,
        name="philo_reader",
        title="Philo-Leser",
        description="Reader view for open_reader (MCP App).",
        mime_type=MIME_TYPE,
        meta=resource_ui_meta(base=""),
    )
    async def reader_view() -> str:
        return reader_html()

    @mcp.resource("philo://typologien")
    async def typology_catalog() -> str:
        """Typology slugs and overview blurbs (structure, not Steiner quotes)."""
        catalog = await list_typologies()
        items = catalog.get("typologies") if isinstance(catalog, dict) else None
        if not isinstance(items, list):
            return "# Typologien\n\n(nicht verfügbar)"
        lines: list[str] = ["# Typologien\n"]
        for t in items:
            if not isinstance(t, dict):
                continue
            slug = t.get("typology_slug") or t.get("slug") or "?"
            title = t.get("title") or slug
            lines.append(f"- **{title}** (`{slug}`)")
        return "\n".join(lines)


def _register_prompts(mcp: MCPServer) -> None:
    """Register MCP prompts."""

    @mcp.prompt()
    async def philo_voice() -> str:
        """The Philo von Freisinn personality and writing style instructions."""
        return _load_philo_voice()


def get_mcp_server() -> MCPServer:
    global _mcp_server
    if _mcp_server is None:
        _mcp_server = _build_mcp_server()
    return _mcp_server


def create_resource_metadata_route() -> Route | None:
    """Create the RFC 9728 Protected Resource Metadata route for the root app."""
    mcp_url = (settings.mcp_base_url or "").strip().rstrip("/")
    base = (settings.supabase_url or "").strip().rstrip("/")
    if not mcp_url or not base:
        return None

    from mcp.server.auth.handlers.metadata import ProtectedResourceMetadataHandler
    from mcp.server.auth.routes import build_resource_metadata_url
    from mcp.shared.auth import ProtectedResourceMetadata

    resource_url = _mcp_resource_url(mcp_url)
    metadata_url = build_resource_metadata_url(resource_url)
    path = urlparse(str(metadata_url)).path
    authorization_servers = [f"{base}/auth/v1"]

    async def endpoint(request):
        from app.mcp_server.aliases import alias_base_for_host

        alias = alias_base_for_host(request.headers.get("host"))
        served = _mcp_resource_url(alias) if alias else resource_url
        metadata = ProtectedResourceMetadata(
            resource=served,
            authorization_servers=authorization_servers,
        )
        return await ProtectedResourceMetadataHandler(metadata).handle(request)

    return Route(path, endpoint=endpoint, methods=["GET", "OPTIONS"])


def create_mcp_app() -> Starlette:
    """Create the MCP ASGI app to be mounted at /mcp in the main FastAPI app."""
    mcp = get_mcp_server()
    mcp_url = (settings.mcp_base_url or "").strip().rstrip("/")

    # Allow the public hostname (ngrok/staging/prod) and configured aliases.
    transport_security = None
    if mcp_url:
        transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=mcp_allowed_hosts(),
        )

    app = mcp.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        transport_security=transport_security,
    )
    return _McpMethodLog(app)  # type: ignore[return-value]


class _McpMethodLog:
    """Log JSON-RPC methods and the client's MCP Apps support (no params, no tokens).

    Stateless HTTP leaves no session to ask later, so ``initialize`` is the one
    place where Claude says whether it renders ``io.modelcontextprotocol/ui``.
    """

    _KEEP = {"initialize", "resources/read", "resources/list", "tools/call", "tools/list"}

    def __init__(self, app) -> None:
        self.app = app

    def __getattr__(self, name: str):  # keep Starlette attributes (router, state, …)
        return getattr(self.app, name)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return
        chunks: list[dict] = []
        body = b""
        while True:
            message = await receive()
            chunks.append(message)
            if message["type"] != "http.request":
                break
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        _log_rpc(body)

        async def replay():
            return chunks.pop(0) if chunks else await receive()

        await self.app(scope, replay, send)


def _log_rpc(body: bytes) -> None:
    import json

    try:
        data = json.loads(body or b"null")
    except ValueError:
        return
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict) or not isinstance(msg.get("method"), str):
            continue
        if msg["method"] not in _McpMethodLog._KEEP:
            logger.info("MCP rpc %s", msg["method"][:80])
            continue
        params = msg.get("params") or {}
        method = msg["method"]
        if method == "initialize":
            caps = params.get("capabilities") or {}
            ui = (caps.get("extensions") or {}).get("io.modelcontextprotocol/ui")
            info = params.get("clientInfo") or {}
            logger.info(
                "MCP initialize client=%s/%s protocol=%s extensions=%s ui=%s",
                info.get("name"), info.get("version"), params.get("protocolVersion"),
                sorted((caps.get("extensions") or {}).keys()), json.dumps(ui)[:300],
            )
        elif method == "resources/read":
            logger.info("MCP rpc resources/read uri=%s", params.get("uri"))
        elif method == "tools/call":
            logger.info("MCP rpc tools/call name=%s", params.get("name"))
        else:
            logger.info("MCP rpc %s", method)
