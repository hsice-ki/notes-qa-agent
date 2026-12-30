# Web UI

`docker compose up web` (or `python -m agent web`) serves the UI and its JSON API at `http://localhost:8000`.

- Requests are accepted only when the Host header is a local name, which blocks DNS rebinding. A browser `Origin` must also be local. POST bodies must be JSON, up to 64 KB (1 MB for `/api/ingest`, so large pastes work).
- Tag changes from the UI use the same approval step as the command line. Nothing is written until you approve. Pending approvals are read from the checkpoint file, so they are still listed after a restart.
- `POST /api/ingest` takes an optional `"mode"` (`captions` or `whisper`); without it the `TRANSCRIPT_MODE` setting is used. `GET /api/status` reports `transcript_mode`. Each job records its mode and the transcript source it used.
- Ingest jobs run one at a time in the server. The job list is saved to `jobs.json` in the data directory. After a restart, jobs that were queued or running are run again in their original order; an interrupted job starts over. The newest 200 finished jobs are kept. A missing or corrupt `jobs.json` is treated as empty.
- Every graph run is serialized by one lock, so two requests cannot decide the same approval.
