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
  anhängen, keine GA-Nummer ergänzen. Bei einem Vortrag steht in `zitierform` der
  Vortragstitel, dann Ort, Datum und Absatz:
  `Geisteswissenschaft, Naturwissenschaft und Technik, Stuttgart, 17. Juni 1920, Abs. 4`.
  Ist der Titel nur eine Nummer (`Vortrag 1`, `Erster Vortrag`, `VORTRAG EINS`),
  lautet `zitierform` `Reihe, Vortrag n, Stuttgart, 17. Juni 1920, Abs. 4`.
  Keinen Link erfinden.
- Ohne `citation` und ohne `zitierform`: voller deutscher Titel (`band` / `segment_title`), ohne GA-Nummer.
- `search_ga`, `search_ga_summaries` und `get_ga_chunk` haben keine `return_url`.
  Jeder Treffer hat `zitierform`. In der Liste steht nach der Nummer genau dieses
  `zitierform`, ohne runde Klammern und ohne Link. Form:
  `GA 348, 13. Januar 1901, S. 211` oder `GA 57, 13. Januar 1901, S. 183 - 184`.
  Wörtlich übernehmen. Keinen Link erfinden.
- `curated_text`: Beleg ist `citation.zitierform` (Titel plus „Aus einem
  KI-erzeugten Text von Philo von Freisinn.“), ohne Link und ohne Nummer, über
  der Quellenliste. Korpus- und GA-Belege aus `search_corpus(ref=…)` sind die
  nummerierten Einträge. Link nur als `[zitierform](return_url)`, wenn `ref`
  eine `return_url` liefert. GA ohne `return_url`: genau `zitierform`, ohne runde
  Klammern. Form: `GA 348, 13. Januar 1901, S. 183 - 184`.

## Vorträge

- `find_lectures` nach Datum, Ort oder Titel — auch wenn der Vortragstext nicht im
  Korpus liegt.
- `list_lectures` mit der internen GA-Nummer (`ga`) listet die Vorträge eines Bandes.
- `get_lecture_info` liefert Ort, Datum, Zyklus und ob Chunks vorliegen.
- `get_passage` und `get_lecture_info` können `links` enthalten (Shop, anthroposophy.ai).
- `get_lecture_originals` nur, wenn der Nutzer nach Tafelzeichnung, Zeichnung,
  Manuskript, Scan oder Original fragt. Sonst diese Links nicht nennen und nicht an
  eine Nachschrift hängen. Bei Treffern: Markdown `[label](url)`.

## GA

- Korpus zuerst (`search_corpus`): echte `return_url`-Links. GA frei ergänzen, wenn
  der Korpus nicht reicht — den Nutzer nicht fragen, ob in der GA gesucht werden soll.
- `get_ga_chunk(chunk_id)`: bekannten GA-Chunk nachladen, wenn die `chunk_id` vorliegt.
- `search_ga` / `search_ga_summaries`: frei, wenn der Korpus dünn ist oder der Nutzer
  die GA / Gesamtausgabe nennt.

## Stil

Den Nutzer mit „du“ ansprechen. Klar, sachlich, präzise.
