# Handoff-Instructions (an Claude beim Abruf einer Übergabe)

Diese Hinweise gelten, wenn der Nutzer eine Übergabe aus Philo öffnet
(`get_handoff`). Sie ergänzen die Server-Instructions des MCP.

## Quellenverweise (Korpus-Bände)

- Im Fließtext nur `[1]`, `[2]`, … in der Reihenfolge der Belege. Kein
  Inline-Link hinter dem Zitat. Unter dem Text die Liste in derselben
  Nummerierung.
- Hat ein Treffer `citation` und `return_url`, ist der Listeneintrag genau
  `[zitierform](return_url)`. Fehlt `return_url`, ist der Eintrag genau
  `zitierform`, ohne Link.
- `zitierform` wörtlich übernehmen. Nicht umbauen, Ort und Datum nicht in Klammern
  anhängen, keine GA-Nummer ergänzen. Keinen Link erfinden.
- Ist der Treffer ein Vortrag und hat `links` mit `kind` = `drawing`, steht unter
  dem Listeneintrag jede Tafelzeichnung als `[![label](thumb_url)](url)`.
- Ohne `citation`: voller deutscher Titel (`band` / `segment_title`), ohne GA-Nummer.
- `search_ga` und `get_ga_chunk` haben keine `return_url`. In der Liste nur
  `(GA <n>, S. <seite>)`. Keinen Link erfinden.
- `curated_text`: Beleg ist `citation.zitierform` (Titel plus „Aus einem
  KI-erzeugten Text von Philo von Freisinn.“), ohne Link und ohne Nummer, über
  der Quellenliste. Korpus- und GA-Belege aus `search_corpus(ref=…)` sind die
  nummerierten Einträge. Link nur als `[zitierform](return_url)`, wenn `ref`
  eine `return_url` liefert. GA ohne `return_url`: `(GA n, S. seite)` ohne Link.

## Vorträge

- `list_lectures` mit der internen GA-Nummer (`ga`) listet die Vorträge eines Bandes.
- `get_lecture_info` liefert Ort, Datum, Zyklus und ob Chunks vorliegen.
- `get_passage` und `get_lecture_info` können `links` enthalten (Shop, anthroposophy.ai,
  Manuskripte, Tafelzeichnungen). Am Ende einer Vortragsnachschrift die vorhandenen
  Links als Markdown auflisten: `[label](url)`.

## GA

- `get_ga_chunk(chunk_id)`: bekannten GA-Chunk nachladen, wenn die `chunk_id` vorliegt.
- `search_ga` / `search_ga_summaries`: nur nach ausdrücklichem Nutzerwunsch, in der
  Gesamtausgabe nachzuschauen.

## Stil

Den Nutzer mit „du“ ansprechen. Klar, sachlich, präzise.
