# Neuer Agent-Chat: MCP-Technologien (Startprompt)

Branch: `cursor/mcp-inbox-korpus-1f29` (bzw. `completing-secondary-texts`)

## Dateien als Kontext

- Gesamtkorpus: `ragscribe/corpus/mcp-technologien-aus-inbox.md`
- Einzeltranskripte: `ragscribe/inbox-mcp/*.md`

## Prompt (in neuen Cloud Agent / Chat einfügen)

```
Lies zuerst vollständig:
- ragscribe/corpus/mcp-technologien-aus-inbox.md
- optional jedes File in ragscribe/inbox-mcp/

Das sind TikTok-Transkripte zur MCP-Ökologie (Model Context Protocol, MCP-Server, Claude-Plugins, programmatic tool calling / Code Mode, Sandboxing).

Aufgabe:
1. Fasse die genannten Technologien und Konzepte sachlich zusammen (Deutsch).
2. Ordne sie: MCP-Klassiker (Tool pro Roundtrip) vs. programmatic tool calling / Code Mode (Code im Sandbox ruft Tools gebündelt auf).
3. Liste erwähnte Produkte/Plugins mit Kurzfunktion (Scrapling MCP, Agent Reach, Claude Code Setup, zLibrary-Integration, Ponytail, …).
4. Leite daraus Empfehlungen für unser ragrun/Philo-MCP-Setup ab (Token-Budget, Tool-Anzahl, OAuth, Sandbox).
5. Markiere, was in den Clips Marketing-Hype ist vs. belastbare Technik.

Stelle Rückfragen nur, wenn du für Schritt 5 etwas aus dem Repo brauchst.
```