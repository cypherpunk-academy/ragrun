# Philo Web (Lesen und Kommentieren)

Web-App zu Plan `ragxxx/plans/in_progress/suche-lesen-web.md`, §2 und §2e/§2f (Schritt 9a+b).
Vite + React + TypeScript, Styles aus `app/reader/assets/book.css` und dem Prototyp
`prototypes/reader-web/`. Spricht nur mit der ragrun-API unter `/web` (`app/api/web_api.py`).

## Lokal starten (gegen den Dev-Server)

```bash
cp .env.example .env.local      # VITE_SUPABASE_URL / VITE_SUPABASE_ANON_KEY des Dev-Projekts eintragen
npm install
npm run dev                     # http://localhost:5173
```

Der Dev-Server leitet `/web` an `RAGRUN_DEV_API` weiter (Standard `http://localhost:8000`,
der Docker-Container `ragrun-api`). Lokal ist deshalb keine CORS-Einstellung nötig.

Anmelden: E-Mail-Code über Supabase, dasselbe Konto wie beim Philo-Connector.

## Seiten

| Pfad | Inhalt |
|------|--------|
| `/` | Startseite: ganzer Korpus |
| `/autor/<slug>` | Werke, Vortragsreihen, Einzelvorträge |
| `/reihe/<id>` | Vortragsreihe (Slug von `reihe`) oder Buch (`source_id`) |
| `/lesen/<source_id>/<segment_index>#<paragraph_id>` | Leseansicht |
| `/p/<paragraph_id>` | Sprung zu einem Absatz |
| `/anmelden` | Anmeldung |

## Prüfen

```bash
npm run typecheck
npm run build
```
