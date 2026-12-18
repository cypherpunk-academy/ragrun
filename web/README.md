# Philo Web (Lesen und Kommentieren)

Web-App zu Plan `ragxxx/plans/in_progress/suche-lesen-web.md`, §2 und §2e/§2f (Schritt 9a+b).
Vite + React + TypeScript, Styles aus `app/reader/assets/book.css` und dem Prototyp
`prototypes/reader-web/`. Spricht nur mit der ragrun-API unter `/web` (`app/api/web_api.py`).

## Lokal starten (gegen den Dev-Server)

```bash
npm install
npm run dev                     # http://localhost:5173
```

Der Dev-Server leitet `/web` an `RAGRUN_DEV_API` weiter (Standard `http://localhost:8000`,
der Docker-Container `ragrun-api`). Lokal ist deshalb keine CORS-Einstellung nötig.

Anmelden: „Mit Claude anmelden“ öffnet Claude mit der Nachricht „Philo, melde mich im Web an“.
Philo ruft das MCP-Tool `web_login` und antwortet mit einem Einmal-Link (10 Minuten), der hier
unter `/anmelden/link?c=…` eine Web-Sitzung (30 Tage) anlegt. Es gilt das Konto des Connectors.
Der Server braucht dafür `RAGRUN_WEB_APP_BASE_URL` (lokal `http://localhost:5173`).

## Seiten

| Pfad | Inhalt |
|------|--------|
| `/` | Startseite: ganzer Korpus |
| `/autor/<slug>` | Werke, Vortragsreihen, Einzelvorträge |
| `/reihe/<id>` | Vortragsreihe (Slug von `reihe`) oder Buch (`source_id`) |
| `/lesen/<source_id>/<segment_index>#<paragraph_id>` | Leseansicht |
| `/p/<paragraph_id>` | Sprung zu einem Absatz |
| `/anmelden` | Anmeldung über Claude |
| `/anmelden/link?c=…&r=…` | Einmal-Link aus `web_login` |

## Ausliefern

Statisch auf Cloudflare (Workers mit statischen Dateien, SPA-Modus), Konfiguration in `wrangler.jsonc`.

```bash
npx wrangler login              # einmal
npm run deploy:staging          # baut gegen https://staging.ragxxx.com, -> https://lesen-staging.ragxxx.com
npm run deploy:production       # baut gegen https://api.ragxxx.com, -> https://lesen.ragxxx.com
```

Auf dem Server (Railway) gehören dazu `RAGRUN_WEB_APP_BASE_URL` und `RAGRUN_CORS_ORIGINS`
mit der Adresse der Web-App. Staging: `https://lesen-staging.ragxxx.com`. Production: `https://lesen.ragxxx.com`.

## Prüfen

```bash
npm run typecheck
npm run build
```

## Leser als MCP App (Prototyp)

Der Leser für Claude (MCP App, `ui://philo/reader/<hash>`; der Hash der gebauten Datei steht in der URI, weil claude.ai die Ansicht nach URI zwischenspeichert) liegt in `src/mcp-app/` und nutzt
`book.css`, `reader.css` und `lib/` mit. Er hat kein Login und speichert kein Token: alle Daten
kommen über die Host-Brücke (`callServerTool`: `get_chapter`, `web_login`).

```bash
npm run build:mcp-app   # schreibt ../app/mcp_server/ui/reader.html (eine Datei, eingecheckt)
```

Nach jeder Änderung an `src/mcp-app/` neu bauen und `reader.html` mit einchecken: das
Docker-Image hat kein Node und liefert die Datei so aus, wie sie im Repo liegt.

Test-Host ohne Claude: `npm run dev`, dann
`/src/mcp-app/dev-host.html?pid=<paragraph_id>` (Quellcode) oder mit `&built=1` (gebaute Datei).
Er ahmt die Brücke nach: `get_chapter` aus der lokalen API, `web_login` ist gefälscht.

Server-Seite: `app/mcp_server/reader_app.py` (Tools `open_reader`, `get_chapter`, Ressource mit
`_meta.ui`). `ui.domain` wird pro Anfrage aus dem Host berechnet, weil Claude sie aus der genauen
Connector-URL ableitet (`sha256("https://<host>/mcp")[:32].claudemcpcontent.com`).
