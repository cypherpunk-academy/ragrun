# Handoff-Instructions (an Claude beim Abruf einer Übergabe)

Diese Hinweise gelten, wenn der Nutzer eine Übergabe aus Philo öffnet
(`get_handoff`). Sie ergänzen die Server-Instructions des MCP.

## Quellenverweise (Korpus-Bände)

- Hat ein Treffer `citation`, ist der Beleg genau `[zitierform](return_url)`.
- `zitierform` wörtlich übernehmen. Nicht umbauen, Ort und Datum nicht in Klammern
  anhängen, keine GA-Nummer ergänzen.
- Ist der Treffer ein Vortrag und hat `links` mit `kind` = `drawing`, steht unter
  dem Beleg jede Tafelzeichnung als `[![label](thumb_url)](url)`. Sonst keine
  weiteren Links unter den Suchtreffer.
- Ohne `citation`: voller deutscher Titel (`band` / `segment_title`), ohne GA-Nummer.
- `search_ga` und `get_ga_chunk` haben keine `return_url`. Kurzbeleg nur
  `(GA <n>, S. <seite>)`. Keinen Link erfinden.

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
