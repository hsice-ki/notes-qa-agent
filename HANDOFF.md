# Handoff

Updated 2026-12-02, overnight run.

## Done
- Phase 1 code on `main` (pushed to the private repo `hsice-ki/notes-qa-agent`): agent, approval gate, redaction, audit, eval runner, Docker, CI.

## In flight
- Real evals for the four models (background). Results land in `evals/results/`; commit them, then release `v0.1.0` if CI is green and the chosen model reaches 80%.
- Branch `phase2-ingestion`: dependencies added; Haiku worker `w7-ingest` writing ingestion.

## Next
- Phase 2: review, real ingest of the six test links (list is in the owner's chat; transcripts stay in `data/`), PR, merge on green CI, `v0.2.0`.
- Phase 3: web UI, `v0.3.0`. Phase 4: retrieval and read-only Notion reader, `v0.4.0`. See `docs/spec.md` section 0.

## Owner decisions
- Transcription runs on this PC, not the SSH server. Slow internet. No logins or cookies.
- May merge own PRs when CI is green; label items for the owner `needs-human-review`.
- Haiku workers; coordinator reviews.

## How to run
`docker compose run --rm agent ask "your question"`
