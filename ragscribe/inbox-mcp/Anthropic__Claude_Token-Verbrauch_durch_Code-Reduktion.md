# Anthropic — Claude Token-Verbrauch durch Code-Reduktion

- Autor: Anthropic
- Thema: Claude Token-Verbrauch durch Code-Reduktion
- Titel: Anthropic's engineers cut Claude's token use by almost 99% on the sam...
- URL: https://www.tiktok.com/@nsaraev.archive/video/7712762248338476310?_r=1&_t=ZG-9BoB2petEV5
- Kurzlink: https://vm.tiktok.com/ZGd487tbW/
- Job: 29f1269a-e47f-4296-97a7-871ac0ef64e6
- Erfasst: 2026-11-29T11:45:13+00:00

Anthropix engineers just cut Claude's token use by almost 99% on the same task. They published exactly how and it's 75 times less content burned with the same tools and models. The trick is Claude stops calling your MCP tools one by one. Instead, it writes code that calls all of them simultaneously and only the answer comes back. Every MCP tool basically becomes its own file, and then Claude will only open the ones that it needs. Then the code filters your data first, so a giant spreadsheet will get cut down, Claude will only read five rows, any emails and phone numbers will get swapped for placeholders, so your models never actually see any of the real data. The one catch is the code has to run in a sandbox, so that has to get set up first. But the best part is Claude saves the code that works as a skill, so next time you ask it to do something, it'll just reuse that toolkit. You can try it yourself right now, just hit the link in my bio.
