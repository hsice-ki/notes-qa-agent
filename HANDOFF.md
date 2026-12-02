# Handoff

Updated 2026-12-02, end of the overnight run.

## Done
- Releases `v0.1.0` (command line agent), `v0.2.0` (video ingestion), `v0.3.0` (web UI), `v0.4.0` (long transcript retrieval, read-only Notion sync). All on `main`.
- The six test links are ingested into `data/notes.json` and into the Docker volume `brainagent_agent-data`. These two copies do not sync with each other.
- The Docker web app is running at http://localhost:8000. Stop it with `docker compose down` (without `-v`, which would delete the volume).

## For the owner
- Issue #2: run the Notion reader with a real token. It has only run against fakes.
- Issue #3: the checkpoint database keeps the question before redaction.
- Issue #4: eval case-011 fails only on "6,200" against "6200".
- PRs #5 and #6 are merged and labelled `needs-human-review`: judge the look of the UI. Keyboard-only and reduced-motion passes were not run.
- Proposed, not applied: deny `Read(**/.env)` and `Edit(**/.env)` in `~/.claude/settings.json`.

## Rules
- Never read, edit, load or upload `.env`. Run `docker compose --env-file .env.example ...` when an assistant runs it.
- Transcripts stay in `data/` and the Docker volume, never in git.

## How to run
`docker compose up web`, then open http://localhost:8000.
