# Settings

Settings come from environment variables. In Docker, `docker-compose.yml` passes them to the container. A value you set in your shell or in `.env` replaces the default.

| Setting | Default | What it does |
|---|---|---|
| `MODEL_NAME` | `google/gemma-4-12b-qat` | Model name as LM Studio lists it. Must support tool calling. |
| `LMSTUDIO_BASE_URL` | `http://host.docker.internal:1234/v1` in Docker, `http://localhost:1234/v1` outside Docker | LM Studio address. Inside a container, `localhost` means the container, so do not use it there. |
| `DATA_DIR` | `/app/data` in Docker, `./data` outside Docker | Where the working notes, audit log and checkpoints are written. |
| `FIXTURES_PATH` | `/app/fixtures/notes.json` in Docker, `./fixtures/notes.json` outside Docker | Source notes file. Copied to `DATA_DIR` on first run. |
| `TRANSCRIPT_MODE` | `captions` | Transcript source for `ingest`: `captions` (YouTube captions, Whisper if none) or `whisper` (always Whisper). Any other value stops the app with an error. |
| `WHISPER_MODEL` | `large-v3-turbo` | Whisper model that `ingest` uses. |
| `WHISPER_DIR` | `DATA_DIR/models` (`/app/data/models` in Docker) | Where the Whisper model is stored. |
| `WEB_HOST` | loopback only | Address the web UI listens on. Compose listens on all interfaces inside the container only; the host port stays on loopback. |
| `TRANSCRIPT_MAX_CHARS` | `24000` | Longest transcript text returned to the model. Longer transcripts are cut to the most relevant passages. Must be at least 1500. |
| `EMBEDDING_MODEL` | `text-embedding-nomic-embed-text-v1.5` | Embedding model in LM Studio that finds notes by meaning and ranks transcript passages. Without it, both use keywords only. |
| `NOTION_TOKEN` | empty | Notion integration secret for `sync-notion`. Read only; set it in `.env` and never commit it. |
| `NOTION_DATABASE_ID` | empty | ID of the Notion inbox database for `sync-notion`. Set it in `.env`. |

The two Notion settings are passed to the `agent` service only, not to `web`.
