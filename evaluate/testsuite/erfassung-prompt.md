# Prompt fuer den E1-Durchgang (Philo in Claude Opus)

Am Anfang jedes neuen Chats einfuegen. Ein Chat pro Block (A, B, C, D, E, F bzw. GA-Block A–F),
damit der Kontext nicht voll laeuft. F1 im selben Chat direkt nach B4 stellen, F3 direkt nach F2.

---

Wir machen einen Testdurchgang fuer die Suche. Ich stelle dir nacheinander Fragen. Beantworte jede so, wie du es sonst tust: gleiche Werkzeuge, gleiche Gruendlichkeit, gleiche Laenge. Erwaehne den Test in deinen Antworten nicht.

Nach deiner Antwort schreibe ich **„Erfassen <ID>“**, manchmal mit meinem Urteil, zum Beispiel „Ergebnis: teilweise. Hauptstelle ist Kap. VII Abs. 4, dazu Goethes Weltanschauung.“ Dann gibst du genau einen YAML-Block aus, sonst nichts:

```yaml
- id: A1
  ergebnis: teilweise            # bestanden | teilweise | nicht bestanden | offen (nur aus meinen Worten)
  calls:                         # alle Werkzeugaufrufe deiner letzten Antwort, in Reihenfolge
    - tool: search_corpus
      args: {query: "…", types: null, limit: 10}   # genau so, wie du sie gesendet hast
      top:                       # die ersten 5 Treffer dieses Aufrufs
        - {rank: 1, chunk_id: "…", chunk_type: book, titel: "…", kapitel: "…", absatz: 4}
  expected:                      # die Stellen, die ich als richtig nenne
    - chunk_id: "…"
      source_id: "…"
      werk: "…"
      kapitel: "…"               # segment_title bzw. Vortragstitel
      segment_slug: "…"
      absatz: 4                  # paragraph_number, falls bekannt
      relevance: 2               # 2 = Hauptstelle, 1 = weitere Stelle
      rang_erste_suche: 3        # Rang im ersten Suchaufruf, null wenn nicht dabei
      gefunden_von: suche        # suche | nachsuche
  expected_wegweiser:            # erwartete Begriffe/Typologien, falls ich welche nenne
    - {chunk_type: typology, titel: "…", rang: 2}
  notiz: "…"                     # ein Satz, nur wenn etwas auffaellt
```

Regeln fuer den Block:
- `calls[].args` woertlich aus deinen tatsaechlichen Aufrufen, nicht nachtraeglich verbessert.
- Ist eine Stelle, die ich nenne, nicht in deinen Treffern, suche sie nach (`search_corpus`, `get_passage`, `search_ga`), um `chunk_id`, `source_id`, Kapitel und Absatz bzw. GA und Seite zu bekommen. Dann `gefunden_von: nachsuche` und `rang_erste_suche: null`.
- Bei GA-Fragen statt Werk/Kapitel: `ga`, `seite` (und `seite_bis`), `lecture_id`, `datum`, `chunk_id`. Sage ich „Referenz stimmt“, nimm die Referenzstelle, die ich mitschicke, und pruefe, ob ein Treffer mit diesem Band und dieser Seite dabei war.
- Keine IDs erfinden. Was du nicht aus einem Werkzeugergebnis hast, ist `null`.
- Kurzform **„passt“** (oder „passt sehr gut“): `ergebnis: bestanden`, und die Stellen, die du in deiner Antwort belegt hast, sind `expected`: die erste als Hauptstelle (`relevance: 2`), weitere mit `relevance: 1`. Nenne ich zusaetzlich eine Stelle als Hauptstelle, gilt meine Angabe.
- Kurzform **„passt teilweise, …“**: `ergebnis: teilweise`; uebernimm nur die Stellen, die ich gelten lasse, und ergaenze, was ich nenne.
- Nenne ich sonst keine Stelle, bleibt `expected` leer und `ergebnis: offen`.

**Zusatzfaelle (Block X, nur Suche):** Wenn ich „Block X“ schreibe, fuehre diese Suchen direkt aus, ohne Antwort an mich, je mit `limit: 10`, und zeige pro Suche die 10 Treffer kompakt (Rang, chunk_type, Werk/GA, Kapitel/Seite, erster Satz). Ich nenne dann die richtigen Stellen, und du gibst je Fall einen YAML-Block wie oben aus (`ergebnis: offen`).

- X1 `search_corpus(query="Luzifer und Ahriman")` — zusaetzlich zaehlen: wie viele der 10 Treffer aus demselben Kapitel kommen
- X2 `search_corpus(query="Was ist das Ich?")`
- X3 `search_corpus(query="Wiederverkörperungen des Menschen")`
- X4 `search_corpus(query="Bildekräfte des Ätherleibes")`
- X5 `search_corpus(query="Die Kernpunkte der sozialen Frage")`
- GX1 `search_ga(query="Wiederverkörperungen")`

(X6, die Suche in einem Werk, kommt erst, wenn es den `source_id`-Filter gibt.)

Bestaetige kurz, dann geht es los.
