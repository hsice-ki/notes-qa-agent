# Setup

1. Install Docker Desktop (Windows or Mac) or Docker Engine (Linux).
2. Install LM Studio, download a model that supports tool calling, and start its local server on port 1234.
   - If the container cannot reach LM Studio, turn on LM Studio's "serve on local network" option and restart the server. The container reaches the host as `host.docker.internal`.
3. Build the image:
   ```
   docker compose build
   ```
4. Optional: copy `.env.example` to `.env` and change a setting. Leave it out to use the defaults.
5. Start the web UI and open http://localhost:8000:
   ```
   docker compose up web
   ```
   Or ask a question from the command line:
   ```
   docker compose run --rm agent ask "your question"
   ```

To run without Docker, install uv and run `uv sync`, then `uv run python -m agent web` (web UI at http://localhost:8000, or `--port N`) or `uv run python -m agent ask "your question"`. In that case LM Studio is reached at `http://localhost:1234/v1` by default.

To run local commands with your `.env` settings (for example the ingest command below), pass the file to uv:

```
uv run --env-file .env python -m agent ingest "https://youtu.be/VIDEO_ID"
```

Without `--env-file`, the settings in `.env` are ignored and the defaults are used.

## Command line

```
docker compose run --rm agent ask "What ratio should I feed my sourdough starter by weight?"
```

The web UI is reachable only from your own computer, and it has no login, so do not change the published port to a public address. Press Ctrl+C to stop it.
