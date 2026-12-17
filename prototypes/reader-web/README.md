# Prototyp Leseansicht (Web)

Klickbare Designreferenz für §2e in `ragxxx/plans/in_progress/suche-lesen-web.md`
(Komponenten K1–K7). Statisches HTML, kein Build, keine API-Aufrufe.

Öffnen (book.css wird relativ aus `app/reader/assets/` geladen, deshalb vom Repo-Root aus ausliefern):

```bash
python3 -m http.server 8765 --bind 127.0.0.1
# http://127.0.0.1:8765/prototypes/reader-web/index.html
# http://127.0.0.1:8765/prototypes/reader-web/autor.html
# http://127.0.0.1:8765/prototypes/reader-web/reihe.html
```

Inhalt: GA 340, Vortrag 12 (Dornach, 4.8.1922), Absätze 1–8 mit echten `paragraph_id`s;
zweizeilige Kontextzeile (Autor → `autor.html`, `Reihe:` → `reihe.html`);
Ausschnitt der Autorenseite und volle Reihenübersicht (14 Vorträge aus dem Katalog);
Beispielkommentare (einer für §5–7, einer für den ganzen Vortrag ohne Absatzbezug) und ein Protokoll mit zwei Einträgen.
Änderungen leben nur im Speicher. Die Philo-Übergabe erfindet eine Handoff-ID, baut die
`claude.ai/new?q=…`-URL und schreibt den geplanten `POST /handoffs`-Payload in die Konsole.

Bedienung:
- Klick auf einen Absatz: aktueller Absatz (orange). Rechtsklick oder ⋯ im Header: Kontextmenü.
- Text markieren → „⋯ Auswahl“ → Menü mit Bezug auf die Auswahl.
- Sprechblase links im Header: Seitenleiste. ☰ an einer Karte: umbenennen, mit Philo bearbeiten, löschen.
- Klick auf eine Karte oder „Kommentar anlegen“ / „Protokoll“: Tab Bearbeiten.
