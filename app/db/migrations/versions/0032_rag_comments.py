"""Comments, bookmarks, protocol entries and handoffs owned by ragrun.

Plan suche-lesen-web §4: the Expo app (ragapp) is discontinued; MCP and the
web frontend read and write these tables through ragrun only.

- rag_comments: comments and bookmarks, contiguous paragraph range
  (from/to paragraph) with a lemma anchor (head of the first, tail of the
  last paragraph), optimistic version, soft delete.
- rag_comment_versions: previous versions (written before each update).
- rag_protocol_entries: study protocol per chapter/lecture
  (source_id + segment_index); no header table.
- rag_handoffs: web -> Claude handoff (5-char id, 24 h).
- rag_lemma_text / rag_find_anchor_paragraph / rag_comments_reanchor:
  move paragraph references after a new paragraph cut in ragprep.

No foreign key to rag_paragraphs on purpose: a migration like 0023
(TRUNCATE rag_paragraphs CASCADE) would otherwise wipe all comments.
ragrun checks paragraph ids when saving.

Server-only tables: RLS on, no policies, no Data API grants (like 0028).
"""
from __future__ import annotations

from alembic import op

revision = "0032_rag_comments"
down_revision = "0031_mcp_query_log"
branch_labels = None
depends_on = None

_TABLES = ("rag_comments", "rag_comment_versions", "rag_protocol_entries", "rag_handoffs")


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_comments (
          id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          user_id            uuid NOT NULL,
          kind               text NOT NULL DEFAULT 'comment',
          title              text,
          content            text NOT NULL DEFAULT '',
          text_type          text NOT NULL DEFAULT 'note',
          status             text NOT NULL DEFAULT 'draft',
          version            integer NOT NULL DEFAULT 1,
          source_id          text,
          segment_index      integer,
          from_paragraph_id  uuid,
          to_paragraph_id    uuid,
          anchor             jsonb,
          anchor_status      text NOT NULL DEFAULT 'ok',
          quote              text,
          conversation_url   text,
          created_by         text NOT NULL DEFAULT 'user',
          created_at         timestamptz NOT NULL DEFAULT now(),
          updated_at         timestamptz NOT NULL DEFAULT now(),
          deleted_at         timestamptz,
          legacy_note_id     text UNIQUE,
          CONSTRAINT rag_comments_range_both
            CHECK ((from_paragraph_id IS NULL) = (to_paragraph_id IS NULL)),
          CONSTRAINT rag_comments_range_anchor
            CHECK (from_paragraph_id IS NULL OR anchor IS NOT NULL),
          CONSTRAINT rag_comments_kind CHECK (kind IN ('comment', 'bookmark')),
          CONSTRAINT rag_comments_bookmark_one_paragraph
            CHECK (kind <> 'bookmark' OR (from_paragraph_id IS NOT NULL AND from_paragraph_id = to_paragraph_id)),
          CONSTRAINT rag_comments_status CHECK (status IN ('draft', 'final')),
          CONSTRAINT rag_comments_anchor_status CHECK (anchor_status IN ('ok', 'moved', 'lost')),
          CONSTRAINT rag_comments_created_by CHECK (created_by IN ('user', 'claude')),
          CONSTRAINT rag_comments_version CHECK (version >= 1)
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_rag_comments_segment "
        "ON rag_comments (user_id, source_id, segment_index) WHERE deleted_at IS NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_rag_comments_kind_updated "
        "ON rag_comments (user_id, kind, updated_at DESC) WHERE deleted_at IS NULL"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_rag_comments_from ON rag_comments (from_paragraph_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_rag_comments_to ON rag_comments (to_paragraph_id)")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_comment_versions (
          id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          comment_id  uuid NOT NULL REFERENCES rag_comments(id) ON DELETE CASCADE,
          version     integer NOT NULL,
          title       text,
          content     text NOT NULL,
          status      text,
          changed_by  text NOT NULL DEFAULT 'user',
          created_at  timestamptz NOT NULL DEFAULT now(),
          CONSTRAINT rag_comment_versions_unique UNIQUE (comment_id, version),
          CONSTRAINT rag_comment_versions_changed_by CHECK (changed_by IN ('user', 'claude'))
        )
        """
    )

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_protocol_entries (
          id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          user_id            uuid NOT NULL,
          source_id          text NOT NULL,
          segment_index      integer NOT NULL,
          entry_type         text NOT NULL,
          content            text NOT NULL,
          from_paragraph_id  uuid,
          to_paragraph_id    uuid,
          anchor             jsonb,
          anchor_status      text NOT NULL DEFAULT 'ok',
          conversation_url   text,
          created_at         timestamptz NOT NULL DEFAULT now(),
          legacy_entry_id    uuid UNIQUE,
          CONSTRAINT rag_protocol_entries_range_both
            CHECK ((from_paragraph_id IS NULL) = (to_paragraph_id IS NULL)),
          CONSTRAINT rag_protocol_entries_range_anchor
            CHECK (from_paragraph_id IS NULL OR anchor IS NOT NULL),
          CONSTRAINT rag_protocol_entries_anchor_status CHECK (anchor_status IN ('ok', 'moved', 'lost'))
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_rag_protocol_entries_segment "
        "ON rag_protocol_entries (user_id, source_id, segment_index, created_at)"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_rag_protocol_entries_from ON rag_protocol_entries (from_paragraph_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_rag_protocol_entries_to ON rag_protocol_entries (to_paragraph_id)")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS rag_handoffs (
          id                 varchar(12) PRIMARY KEY,
          user_id            uuid NOT NULL,
          source_id          text,
          segment_index      integer,
          from_paragraph_id  uuid,
          to_paragraph_id    uuid,
          comment_id         uuid REFERENCES rag_comments(id) ON DELETE SET NULL,
          marked_text        text,
          user_question      text,
          return_url         text,
          created_at         timestamptz NOT NULL DEFAULT now(),
          expires_at         timestamptz NOT NULL DEFAULT (now() + interval '24 hours')
        )
        """
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_rag_handoffs_user ON rag_handoffs (user_id)")

    # Normalized word sequence, same rules as ragprep normalizeForCompare +
    # normalizeLemma (soft hyphens and tags removed, lower case, edges stripped).
    op.execute(
        r"""
        CREATE OR REPLACE FUNCTION rag_lemma_text(t text) RETURNS text
        LANGUAGE sql IMMUTABLE AS $$
          SELECT coalesce(string_agg(w, ' ' ORDER BY ord), '')
          FROM (
            SELECT regexp_replace(tok, '^[^[:alnum:]]+|[^[:alnum:]]+$', '', 'g') AS w, ord
            FROM regexp_split_to_table(
                   lower(btrim(regexp_replace(
                     regexp_replace(replace(coalesce(t, ''), U&'\00AD', ''), '<[^>]+>', '', 'g'),
                     '\s+', ' ', 'g'))),
                   ' ') WITH ORDINALITY AS x(tok, ord)
          ) s
          WHERE w <> ''
        $$
        """
    )
    # Active paragraph in the same chapter whose head/tail equals the lemmas,
    # else the one paragraph whose text contains them in order. NULL if none
    # or more than one.
    op.execute(
        """
        CREATE OR REPLACE FUNCTION rag_find_anchor_paragraph(
          p_source_id text, p_segment_slug text, p_lemmas jsonb, p_side text
        ) RETURNS uuid
        LANGUAGE plpgsql STABLE AS $$
        DECLARE
          v_ids uuid[];
          v_seq text;
        BEGIN
          IF p_lemmas IS NULL OR jsonb_typeof(p_lemmas) <> 'array' OR jsonb_array_length(p_lemmas) = 0 THEN
            RETURN NULL;
          END IF;
          SELECT array_agg(id) INTO v_ids
          FROM rag_paragraphs
          WHERE source_id = p_source_id
            AND segment_slug IS NOT DISTINCT FROM p_segment_slug
            AND deprecated_at IS NULL
            AND lemma_fingerprint -> p_side = p_lemmas;
          IF coalesce(array_length(v_ids, 1), 0) = 1 THEN
            RETURN v_ids[1];
          ELSIF coalesce(array_length(v_ids, 1), 0) > 1 THEN
            RETURN NULL;
          END IF;
          SELECT string_agg(value, ' ' ORDER BY ord) INTO v_seq
          FROM jsonb_array_elements_text(p_lemmas) WITH ORDINALITY AS e(value, ord);
          SELECT array_agg(id) INTO v_ids
          FROM rag_paragraphs
          WHERE source_id = p_source_id
            AND segment_slug IS NOT DISTINCT FROM p_segment_slug
            AND deprecated_at IS NULL
            AND position(' ' || v_seq || ' ' IN ' ' || rag_lemma_text(text_raw) || ' ') > 0;
          IF coalesce(array_length(v_ids, 1), 0) = 1 THEN
            RETURN v_ids[1];
          END IF;
          RETURN NULL;
        END;
        $$
        """
    )
    # Re-anchor comments and protocol entries whose from/to paragraph was
    # deprecated by a new paragraph cut. Returns the number of rows touched.
    op.execute(
        """
        CREATE OR REPLACE FUNCTION rag_comments_reanchor(p_source_id text DEFAULT NULL)
        RETURNS integer
        LANGUAGE plpgsql AS $$
        DECLARE
          r record;
          v_from uuid;
          v_to uuid;
          v record;
          v_n integer := 0;
          v_ok boolean;
        BEGIN
          FOR r IN
            SELECT 'c'::text AS tbl, c.id, c.from_paragraph_id, c.to_paragraph_id, c.anchor,
                   pf.source_id AS f_src, pf.segment_slug AS f_slug, pf.deprecated_at AS f_dep,
                   pt.source_id AS t_src, pt.segment_slug AS t_slug, pt.deprecated_at AS t_dep
            FROM rag_comments c
            JOIN rag_paragraphs pf ON pf.id = c.from_paragraph_id
            JOIN rag_paragraphs pt ON pt.id = c.to_paragraph_id
            WHERE (pf.deprecated_at IS NOT NULL OR pt.deprecated_at IS NOT NULL)
              AND (p_source_id IS NULL OR pf.source_id = p_source_id)
            UNION ALL
            SELECT 'p'::text, e.id, e.from_paragraph_id, e.to_paragraph_id, e.anchor,
                   pf.source_id, pf.segment_slug, pf.deprecated_at,
                   pt.source_id, pt.segment_slug, pt.deprecated_at
            FROM rag_protocol_entries e
            JOIN rag_paragraphs pf ON pf.id = e.from_paragraph_id
            JOIN rag_paragraphs pt ON pt.id = e.to_paragraph_id
            WHERE (pf.deprecated_at IS NOT NULL OR pt.deprecated_at IS NOT NULL)
              AND (p_source_id IS NULL OR pf.source_id = p_source_id)
          LOOP
            v_from := CASE WHEN r.f_dep IS NULL THEN r.from_paragraph_id
                           ELSE rag_find_anchor_paragraph(r.f_src, r.f_slug, r.anchor -> 'head', 'head') END;
            v_to := CASE WHEN r.t_dep IS NULL THEN r.to_paragraph_id
                         ELSE rag_find_anchor_paragraph(r.t_src, r.t_slug, r.anchor -> 'tail', 'tail') END;
            v_ok := false;
            IF v_from IS NOT NULL AND v_to IS NOT NULL THEN
              SELECT pf.source_id AS src, pf.segment_index AS fsi, pt.segment_index AS tsi,
                     pf.paragraph_number AS fnum, pt.paragraph_number AS tnum
                INTO v
              FROM rag_paragraphs pf, rag_paragraphs pt
              WHERE pf.id = v_from AND pt.id = v_to;
              v_ok := FOUND AND v.src IS NOT NULL AND v.fsi = v.tsi AND v.fnum <= v.tnum;
            END IF;
            IF v_ok THEN
              IF r.tbl = 'c' THEN
                UPDATE rag_comments
                   SET from_paragraph_id = v_from, to_paragraph_id = v_to,
                       source_id = v.src, segment_index = v.fsi,
                       anchor_status = 'moved', updated_at = now()
                 WHERE id = r.id;
              ELSE
                UPDATE rag_protocol_entries
                   SET from_paragraph_id = v_from, to_paragraph_id = v_to,
                       source_id = v.src, segment_index = v.fsi,
                       anchor_status = 'moved'
                 WHERE id = r.id;
              END IF;
            ELSE
              IF r.tbl = 'c' THEN
                UPDATE rag_comments SET anchor_status = 'lost' WHERE id = r.id;
              ELSE
                UPDATE rag_protocol_entries SET anchor_status = 'lost' WHERE id = r.id;
              END IF;
            END IF;
            v_n := v_n + 1;
          END LOOP;
          RETURN v_n;
        END;
        $$
        """
    )

    for table in _TABLES:
        op.execute(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
        op.execute(
            f"""
            DO $$ BEGIN
              REVOKE ALL ON TABLE public.{table} FROM anon, authenticated;
            EXCEPTION WHEN undefined_object THEN NULL;
            END $$;
            """
        )
    for fn in (
        "rag_comments_reanchor(text)",
        "rag_find_anchor_paragraph(text, text, jsonb, text)",
        "rag_lemma_text(text)",
    ):
        op.execute(
            f"""
            DO $$ BEGIN
              REVOKE EXECUTE ON FUNCTION {fn} FROM public, anon, authenticated;
            EXCEPTION WHEN undefined_object THEN NULL;
            END $$;
            """
        )


def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS rag_comments_reanchor(text)")
    op.execute("DROP FUNCTION IF EXISTS rag_find_anchor_paragraph(text, text, jsonb, text)")
    op.execute("DROP FUNCTION IF EXISTS rag_lemma_text(text)")
    op.execute("DROP TABLE IF EXISTS rag_handoffs")
    op.execute("DROP TABLE IF EXISTS rag_protocol_entries")
    op.execute("DROP TABLE IF EXISTS rag_comment_versions")
    op.execute("DROP TABLE IF EXISTS rag_comments")
