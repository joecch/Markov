---
description: Show the current 60-day VIX regime for S&P 500 — the FULL BET vs HALVE decision
---

Run the regime script using the project virtual environment:

    /Users/joecheung/Claude/Markov/.venv/bin/python /Users/joecheung/Claude/Markov/vix_regime_now.py

Then present the result to the user as a clean Markdown table (the chat renders Markdown, not raw HTML). Show the snapshot table with these rows in order: Trading day, S&P 500 close, VIX now, VIX 60-day mean, VIX 60-day std, VIX z-score, Halve threshold, and "Halve bet?". Lead with a one-line verdict stating whether today is FULL BET ($100) or HALVE ($50). Keep it short — the two fields that matter most are the Trading day and the Halve bet? decision.
