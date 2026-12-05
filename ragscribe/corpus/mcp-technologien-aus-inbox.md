# MCP & verwandte Technologien — Korpus aus ragscribe/inbox

Quelle: Branch `completing-secondary-texts`, gefiltert nach MCP, MCP-Servern, programmatischem Tool-Calling und expliziten MCP-Plugins (6 Transkripte, Stand Inbox).

---

## 1. Valeri — Cloudflare Code Mode für MCP-Tools

- Autor: Valeri
- Job: 935196a6-5ecd-455d-8184-6d57a14c45f1
- URL: https://vm.tiktok.com/ZGd4Njjr6/

Cloudflare just shrank 1.1 million tokens of MCP tools down to 1000. MCP is done. So MCP has your agent ping the model on every tool call. Cloudflare burned 1.17 million tokens running one workflow. So they built code mode and dropped the same job to a thousand tokens. Your MCP tools turn into a TypeScript API. The model writes a chain script that runs in a sandbox. Boom! Anthropic calls this programmatic tool calling, which is basically the same idea in Claude. DM me code and I'll send the Cloudflare breakdown. Let's go!

---

## 2. Anthropic — Claude Token-Verbrauch durch Code-Reduktion (programmatic MCP)

- Autor: Anthropic
- Job: 29f1269a-e47f-4296-97a7-871ac0ef64e6
- URL: https://vm.tiktok.com/ZGd487tbW/

Anthropix engineers just cut Claude's token use by almost 99% on the same task. They published exactly how and it's 75 times less content burned with the same tools and models. The trick is Claude stops calling your MCP tools one by one. Instead, it writes code that calls all of them simultaneously and only the answer comes back. Every MCP tool basically becomes its own file, and then Claude will only open the ones that it needs. Then the code filters your data first, so a giant spreadsheet will get cut down, Claude will only read five rows, any emails and phone numbers will get swapped for placeholders, so your models never actually see any of the real data. The one catch is the code has to run in a sandbox, so that has to get set up first. But the best part is Claude saves the code that works as a skill, so next time you ask it to do something, it'll just reuse that toolkit. You can try it yourself right now, just hit the link in my bio.

---

## 3. byalmuyousef — Claude-Plugins zum Web-Scraping (inkl. Scrapling MCP)

- Autor: byalmuyousef
- Job: 8137c6d6-a5a0-4cea-81ff-51d409a206f2
- URL: https://vm.tiktok.com/ZGd42JuVp/

These are the three cloud plugins to scrape anything off the internet. The first one is ScrapeGraph AI. This is a simple scraper that lets you scrape any website with just a simple prompt. And the best thing about it, it will come back with clean, structured data. Second one is Agent Reach. This one is extremely famous and it's for a reason. It can scrape any gated platform like X, Instagram, YouTube, all of these. And finally, Scrapling MCP. This one is the strongest of the three. It adapts to any website, captcha, platform updates, or anything. Unlike the other ones which sometimes break if the layout of the website changes, this one adapts over time. Anyway, here they are. Go and use them yourself.

---

## 4. ionworks — Claude Code Eisberg (Stufe 2: Skills & MCP)

- Autor: ionworks
- Job: a7a61981-f4dd-46ce-a4b8-4ab5602bd6a8
- URL: https://vm.tiktok.com/ZGd428m7j/

Der Claude Code Iceback Ab welcher Stufe steigst du aus? Ich als Informatikstudent benutze Claude Code jeden Tag. Ganz unten wartet die Stufe, auf der dein PC zu einer Code Factory wird. Stufe 1 Claude.MD Plan Mode und Schrägstrich Compact Claude merkt sich dein Projekt und plant, bevor er überhaupt eine Datei anfasst. Stufe 2 Slash Rewind Skills und MCP Jede Änderung rückgängig machen wiederverwendbare Workflows dank Skills und das Verbinden jeder App per MCP. Bis hierhin kommen viele, ab jetzt wird's dünn. Stufe 3. Hooks, Subagents und Plugins. Eine Hook läuft jedes Mal. Nicht nur wenn Claude gerade daran denkt. Stufe 4. Worktrees, Sandboxing und Headless Mode. Damit kann man parallele Sessions erstellen, die sich nicht gegenseitig in die Quere kommen. Und Claude läuft jetzt in deinen Script. Und jetzt die Stufe, bei der kaum noch einer mitkommt. Stufe 5 Agent Teams und Agent SDKs. ClaudeCode wird dabei zu einer Bibliothek in deiner eigenen App und mehrere Agents gleichzeitig bauen an deinem Projekt. Dein PC wird zur Codefabrik. Bei welcher Stufe bist du ausgestiegen? Schreib deine Zahl in die Kommentare.

---

## 5. Maximilian Kauffmann — Claude-Code-Plugins (u. a. MCP-Server-Empfehlung)

- Autor: Maximilian Kauffmann
- Job: db623142-3533-4409-ab2d-7d10f6c0f8b6
- URL: https://vm.tiktok.com/ZGd4h3KYS/

Das sind gerade die 25 besten Claude-Code-Plugins auf GitHub, die dein Claude zehnmal besser machen. Und alle sind komplett kostenlos. Ponytail optimiert, was dein Claude-Code ausgeht. Laut Tests spart es fast die Hälfte der Tokens, ganz ohne an Genauigkeit zu verlieren. Unslot macht aus deinen hässlichen, valk-gecodeten Apps etwas, das aussieht, als hätten es Designer gemacht. Das Elephant Goldfish-Modell sorgt dafür, dass deine KI weniger fehlerhaften, schlampigen Code schreit. Googles eigene Entwickler nutzen es schon jeden Tag. Mit Agent Reach liest deine KI fast alles im Internet aus. Sogar Plattformen mit Login wie LinkedIn, Instagram, X und Reddit, ohne einen Cent zu zahlen. Claude Code Setup ist ein offizielles Plugin von Anthropic, das dein ganzes Projekt durchsucht. Es empfiehlt dir die besten Hooks, Skills, Subagenten und MCP Server für dein Projekt und lässt alles Unnötige weg. Es gibt noch 20 weitere, die hier nicht mehr reingepasst haben. Wenn du also die ganze Liste willst, kommentiere Plugins.

---

## 6. Nick Saraev — Z-Library KI-Agent (Plugin / MCP-Server)

- Autor: Nick Saraev
- Job: eba6c0c5-df74-4cc3-ba87-fe75be535971
- URL: https://vm.tiktok.com/ZGd4rTXCH/

You can now have Cloud Code find and download books for you from one of the world's biggest ebook libraries. It's called zLibrary, and it just got its own AI agent integration. Just ask your agent for a book by name, and it'll search the library for you. Then it'll check which formats are available. Then it downloads the books for you right from your agent. It connects through plugins or an MCP server, and it works with Cloud Code, Codex, and even Grok. Plus it works on Windows, Mac OS, and Linux. Follow me for more AI news like today.