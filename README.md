# Notes Q&A Agent

An agent that answers questions from your saved notes and video transcripts, and cites the note each answer came from. It runs a local model through LM Studio. It has a web UI on your own PC and a command line. The only write it can make is changing a note's tags, and only after you approve it.

Status: v1 with ingest and the web UI. Notes come from a local file (`fixtures/notes.json` at first, then `DATA_DIR/notes.json`), and `sync-notion` can read them from a Notion inbox. All fixture content is invented.

## How to run

```
docker compose up web
```

Then open http://localhost:8000.

LM Studio must be running on the host first (see Setup). Press Ctrl+C to stop. The web UI listens only on `127.0.0.1` on your PC, and it has no login, so do not change the published port to a public address.

### Command line

```
docker compose run --rm agent ask "What ratio should I feed my sourdough starter by weight?"
```

## Setup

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

To run without Docker, install uv and run `uv sync`, then `uv run python -m agent web` (web UI at http://127.0.0.1:8000, or `--port N`) or `uv run python -m agent ask "your question"`. In that case LM Studio is reached at `http://localhost:1234/v1` by default.

To run local commands with your `.env` settings (for example the ingest command below), pass the file to uv:

```
uv run --env-file .env python -m agent ingest "https://youtu.be/VIDEO_ID"
```

Without `--env-file`, the settings in `.env` are ignored and the defaults are used.

## Add a video

`ingest` saves a YouTube or Instagram video as a searchable note and writes it to `notes.json`. The transcript comes from one of three modes, chosen by `TRANSCRIPT_MODE` or by `--mode`:

- `captions` (the default): reads the video's own captions with `yt-dlp`, without downloading audio. It prefers uploaded captions in the video's language, then automatic captions in the language the video is spoken in. Machine translations are never used. If the video has no usable captions (Instagram reels usually have none), it falls back to Whisper and says so.
- `whisper`: downloads the audio with `yt-dlp` and transcribes it with a local Whisper model.
- `combined` (experimental, not the default): does both. The captions and the Whisper segments are each redacted, cut into 2-minute windows by start time, and sent window by window to the local LM Studio model, which writes one merged transcript for each window. Only words the two sources support are allowed. A window the model cannot write (empty, more than 25 percent off in length, or an error) keeps its Whisper text. If the model server is not reachable, the whole video keeps its Whisper text and the job says why. A video without usable captions (Instagram) uses Whisper alone and never calls the model. The note's transcript is the merged text, with `[EMAIL]`, `[PHONE]` and `[API_KEY]` placeholders; the two originals are kept unredacted in the note as `transcript_captions` and `transcript_whisper`, shown collapsed in the note view, and never sent to the model. The header reads `Transcript: combined (N of M windows merged)`. Each video writes one `transcript_merge` audit event with the window counts. Combined mode is on its own branch until the owner approves it.

```
uv run python -m agent ingest --mode captions "https://youtu.be/VIDEO_ID"
uv run python -m agent ingest --mode whisper "https://www.instagram.com/reel/CODE/"
uv run python -m agent ingest --mode combined "https://youtu.be/VIDEO_ID"
```

```
docker compose run --rm agent ingest "https://youtu.be/VIDEO_ID" "https://www.instagram.com/reel/CODE/"
```

- Only `https` links to `youtube.com`, `youtu.be`, `instagram.com` and their `www.`/`m.` names are accepted. Playlists are not downloaded.
- The web UI's Add video screen takes pasted text and has a "Transcript source" dropdown that applies to the whole batch. It starts on the `TRANSCRIPT_MODE` setting. The dropdown offers `combined` as experimental.
- The web UI's Add video screen takes pasted text. It finds every single-video link in it (`/watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, `/reel/`, `/reels/`, `/p/`, `/tv/`, and `instagram.com/USER/reel/`), queues up to 50 new videos per submission, and leaves the rest in the box. Channels, playlists and other sites are ignored and counted.
- A video that is already saved is skipped, with a link to its note. Tick "Redo saved videos" to replace those notes. The note ID and tags are kept, whatever URL form was saved.
- The first Whisper transcript downloads the Whisper model, about 1.6 GB. It is saved in the data volume, so later runs do not download it again. Use a fast connection for the first run.
- Ingesting the same link again replaces the transcript and description and keeps the note ID and tags.
- Each link prints `note-NNN  title` and `  transcript: <source>` on success, for example `captions (automatic)` or `whisper`. A failed link prints an error and the rest still run. The command exits with 1 if any link failed.
- Each note header records its source on the third line, after `Uploader:`: `Transcript: captions (uploaded)`, `Transcript: captions (automatic)` or `Transcript: whisper`.
- No cookies or logins are used, so private or login-only videos fail.

## Settings

Settings come from environment variables. In Docker, `docker-compose.yml` passes them to the container. A value you set in your shell or in `.env` replaces the default.

| Setting | Default | What it does |
|---|---|---|
| `MODEL_NAME` | `google/gemma-4-12b-qat` | Model name as LM Studio lists it. Must support tool calling. |
| `LMSTUDIO_BASE_URL` | `http://host.docker.internal:1234/v1` in Docker, `http://localhost:1234/v1` outside Docker | LM Studio address. Inside a container, `localhost` means the container, so do not use it there. |
| `DATA_DIR` | `/app/data` in Docker, `./data` outside Docker | Where the working notes, audit log and checkpoints are written. |
| `FIXTURES_PATH` | `/app/fixtures/notes.json` in Docker, `./fixtures/notes.json` outside Docker | Source notes file. Copied to `DATA_DIR` on first run. |
| `TRANSCRIPT_MODE` | `captions` | Transcript source for `ingest`: `captions` (YouTube captions, Whisper if none), `whisper` (always Whisper), or `combined` (experimental: captions and Whisper merged by the local model). Any other value stops the app with an error. |
| `WHISPER_MODEL` | `large-v3-turbo` | Whisper model that `ingest` uses. |
| `WHISPER_DIR` | `DATA_DIR/models` (`/app/data/models` in Docker) | Where the Whisper model is stored. |
| `WEB_HOST` | `127.0.0.1` | Address the web UI listens on. Compose sets `0.0.0.0` inside the container only; the host port stays on `127.0.0.1`. |
| `TRANSCRIPT_MAX_CHARS` | `24000` | Longest transcript text returned to the model. Longer transcripts are cut to the most relevant passages. Must be at least 1500. |
| `EMBEDDING_MODEL` | `text-embedding-nomic-embed-text-v1.5` | Embedding model in LM Studio that ranks transcript passages. Must be loaded in LM Studio; without it, keyword scoring is used. |
| `NOTION_TOKEN` | empty | Notion integration secret for `sync-notion`. Read only; set it in `.env` and never commit it. |
| `NOTION_DATABASE_ID` | empty | ID of the Notion inbox database for `sync-notion`. Set it in `.env`. |

The two Notion settings are passed to the `agent` service only, not to `web`.

## Sync the Notion inbox

`sync-notion` reads your Notion inbox database and saves each page as a note. It is read only: it never writes to Notion.

1. Create an internal integration at https://www.notion.so/profile/integrations with only the "Read content" capability, and copy its secret.
2. Open the inbox database, choose "..." > Connections, and add the integration.
3. In `.env`, set `NOTION_TOKEN` to the secret and `NOTION_DATABASE_ID` to the 32-character ID in the database link (see `.env.example`).
4. Run it:

```
uv run --env-file .env python -m agent sync-notion
```

or in Docker:

```
docker compose run --rm agent sync-notion
```

What it does:

- Each page becomes one note. The title comes from the title property. Tags come from a multi-select property named `Tags`, plus `notion`.
- Text comes from paragraph, heading, list, to-do, quote, code and callout blocks. Blocks after a heading named "Transcript" form the transcript, up to the next heading of the same or a higher level. So do the children of a toggle named "Transcript".
- The first line of each note is `Source: <page URL>`. Running the sync again replaces that note, so nothing is duplicated. Tags you changed locally are kept.
- A page with no link is skipped and counted in the output.
- It reads up to 4 levels of nested blocks, and retries an HTTP 429 up to 3 times, waiting as long as `Retry-After` says (at most 60 seconds).
- Only two Notion requests are made: a database query and a block children read.
- The token and the database ID are never printed, logged or saved. If either is missing, the command prints which variable is missing and exits with 1.
- **The layout of the real inbox is not known yet.** The mapping above follows the Notion API documentation and is tested against fake pages only. Run it on the real inbox, then check the first few notes before you rely on the result.

## Long transcripts

A transcript longer than `TRANSCRIPT_MAX_CHARS` is not sent whole. The model's `get_transcript` call returns only the passages most relevant to the question, in their original order, each labelled `[passage i of N]`, with a first line that says they are excerpts.

- The whole transcript is redacted before it is cut into passages of about 1200 characters, so a secret cannot be split across two passages and get through.
- Passages are scored with embeddings from `EMBEDDING_MODEL` (LM Studio's OpenAI-compatible `embeddings` endpoint), combined with keyword overlap. nomic-embed models get their `search_document:` and `search_query:` prefixes.
- If the embedding call fails, or the client has no embeddings, the passages are scored by keywords only, and an `error` line is written to the audit log. The run does not fail.
- Transcripts within the limit are returned unchanged.
- `get_note` ends with a line saying the note has a transcript, so the model reads it before it says the notes lack an answer.

## Web UI

`docker compose up web` (or `python -m agent web`) serves the UI and its JSON API at `http://localhost:8000`.

- Requests are accepted only when the Host header is `localhost` or `127.0.0.1`, which blocks DNS rebinding. A browser `Origin` must also be local. POST bodies must be JSON, up to 64 KB (1 MB for `/api/ingest`, so large pastes work).
- Tag changes from the UI use the same approval step as the command line. Nothing is written until you approve. Pending approvals are read from the checkpoint file, so they are still listed after a restart.
- `POST /api/ingest` takes an optional `"mode"` (`captions`, `whisper` or `combined`); without it the `TRANSCRIPT_MODE` setting is used. `GET /api/status` reports `transcript_mode`. Each job records its mode and the transcript source it used.
- Ingest jobs run one at a time in the server. The job list is saved to `jobs.json` in the data directory. After a restart, jobs that were queued or running are run again in their original order; an interrupted job starts over. The newest 200 finished jobs are kept. A missing or corrupt `jobs.json` is treated as empty.
- Every graph run is serialized by one lock, so two requests cannot decide the same approval.

## Approval and resume

Only `update_note_tags` writes, and it always stops first. The agent prints the proposed change and asks:

```
Proposed change:
  note:     note-001
  tags now: cooking, bread
  tags new: cooking, bread, starter
Approve? [yes/no]
```

- `yes` applies the change.
- `no` writes nothing and tells the model the change was rejected.
- Closing the prompt (Ctrl+C or end of input) writes nothing and prints a thread ID.

The first line of every run prints `Thread: <id>`. To answer a paused approval later, including after a restart:

```
docker compose run --rm agent resume <thread_id>
```

The paused state is saved in the SQLite checkpoint file in the data volume, so it survives the container being removed.

## Audit log

Every request, tool call with its arguments, redacted tool result, approval request, approval decision and final answer is appended to `audit.jsonl` in the data directory. Each line is one JSON object with a timestamp and a `thread_id`.

In Docker the data directory is the named volume `agent-data`. Compose names it `<folder>_agent-data`; for this folder that is `brainagent_agent-data`. To read the log:

```
docker compose run --rm --entrypoint cat agent /app/data/audit.jsonl
```

On Git Bash, put `MSYS_NO_PATHCONV=1` in front of that command, or Git Bash rewrites `/app/data` into a Windows path. To find the volume name on your machine, run `docker volume ls`.

Other files in the volume:

- `notes.json`: the working copy of the notes. Tag changes go here, never into `fixtures/`.
- `checkpoints.sqlite`: LangGraph checkpoints, used by `resume`.
- `jobs.json`: the ingest job queue (see the Web UI section).

## Tests

```
uv sync
uv run pytest -q
```

The tests use a fake model, fake embeddings and fake Notion pages. They never call LM Studio or the Notion API.

Tests use a fake model. They check redaction, the approval gate, the audit log, the note tools, and the web server (security checks, approvals, pending after restart, ingest jobs). The web tests start the server on a random port with temporary data.

## Model tool-calling check

Before you trust a model, check that it can make a tool call:

```
uv run python evals/check_models.py
uv run python evals/check_models.py google/gemma-4-12b-qat qwen3.5-0.8b
```

With no names, it checks the four models listed in the script. It prints each reply and writes `evals/results/tool-calling.json`. This script reads `LMSTUDIO_BASE_URL` and defaults to `http://localhost:1234/v1`, so run it on the host, not in the container.

## Evals

Eval cases are in `evals/cases.jsonl`. Each case has a question, the note ID the answer must cite, and short facts the answer must contain. A case passes when the right note is cited, that note was read in the run, and every fact appears in the answer (case-insensitive; thousands separators are ignored, so `6,200` matches `6200`). The pass threshold is 80%.

```
uv run python evals/run_evals.py                  # real model from MODEL_NAME, via LMSTUDIO_BASE_URL
uv run python evals/run_evals.py --model A B      # compare several models
uv run python evals/run_evals.py --fake           # scorer check with a fake model, no LM Studio
```

Real results are saved per model and per commit in `evals/results/`. Commit them when you run real evals.

CI runs `--fake` only. A green CI run checks that the tests and the scorer work. It does not show that a model reaches 80%. Read `evals/results/` for that.

## Release checklist

- [ ] Tests pass: `uv run pytest -q`.
- [ ] Real evals run and their results are committed in `evals/results/`.
- [ ] Check security advisories for LangGraph and LangChain before each release. This project pins `langgraph` and `langgraph-checkpoint-sqlite` directly. Check LangChain too if it appears in `uv.lock`.
- [ ] `docker compose build` succeeds and `docker compose run --rm agent --help` prints usage.
- [ ] `docker compose up web` serves http://localhost:8000.

## Limits

- Notion is read only, and its inbox layout is not confirmed yet (see Sync the Notion inbox).
- Notes are not created from Notion pages on their own; `sync-notion` must be run by hand.
- The question is redacted before it is saved, logged or sent to the model. `checkpoints.sqlite` files written before this change can still hold questions as typed. Treat the data volume as sensitive.
- Redaction covers emails, phone numbers and API-key patterns. It does not cover every kind of personal data.
- The model must support tool calling. A model that does not will stop the run with a logged error.
