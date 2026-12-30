# Approval and audit log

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

In Docker the data directory is the named volume `agent-data`. Compose names it `<folder>_agent-data`, so it is `notes-qa-agent_agent-data` for a clone in the default folder. To read the log:

```
docker compose run --rm --entrypoint cat agent /app/data/audit.jsonl
```

On Git Bash, put `MSYS_NO_PATHCONV=1` in front of that command, or Git Bash rewrites `/app/data` into a Windows path. To find the volume name on your machine, run `docker volume ls`.

Other files in the volume:

- `notes.json`: the working copy of the notes. Tag changes go here, never into `fixtures/`.
- `checkpoints.sqlite`: LangGraph checkpoints, used by `resume`.
- `jobs.json`: the ingest job queue (see [Web UI](web-ui.md)).
- `note_vectors.json`: cached note embeddings for search. Safe to delete.
