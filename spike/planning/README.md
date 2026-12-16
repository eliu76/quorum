# Phase 0 spike: how to run it

Commands are for Windows (PowerShell) with an NVIDIA RTX 5070 and the llama.cpp CUDA 13.5
release build. Run `pixi` commands from the repository root; they are the same on any OS.

## 1. Write the prompts

    pixi run spike-prompts

This writes `spike/planning/prompts/S1.txt` to `S5.txt`. They hold the panel and the output
schema, never an answer.

## 2. Local model

Start the server in one PowerShell window (from the folder holding `llama-server.exe` and
the model; Qwen3.5-9B Q6_K fits in 12 GB of VRAM):

    .\llama-server.exe -m .\Qwen3.5-9B-Q6_K.gguf --port 8080 -ngl 99 -c 8192

Run the planner in another window (3 seeds, temperature 0.7, results cached by prompt, model,
seed and temperature, so a re-run costs nothing):

    pixi run spike-local --model qwen3.5-9b --seeds 3

If the server is not running you get one error naming `http://localhost:8080`. Use
`--base-url` for another address. An invalid plan (unknown parent, marker not in the panel,
cycle) is recorded in `spike/planning/runs/local/S*_seed*.failed.json` and the next seed runs.

## 3. Frontier model (by hand)

Paste each `spike/planning/prompts/S*.txt` into a free frontier chat. Save the JSON reply
(a fenced block is fine) to `spike/planning/pasted/S1.json` ... `S5.json`.

## 4. Score

    pixi run spike-score

Writes into `spike/planning/`:

- `results.md`: per panel and planner recovered populations, edge agreement, invented
  markers, plus the decision rule (beats the template on at least 3 of 5; sensible on at
  least 3 of 5).
- `rating_sheet.md`: every hierarchy, shuffled and anonymized. Write `sensible`, `partly` or
  `not` after each `Rating:` (see `RUBRIC.md`). Do not open `rating_key.json` until done.
- `rating_key.json`: maps item ids back to panel, planner and seed.

Run `pixi run spike-score` again after rating; ratings are kept and the decision line in
`results.md` goes from `pending` to `GO` or `RESHAPE`.
