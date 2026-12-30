# Development

## Tests

```
uv sync
uv run pytest -q
```

The tests use a fake model, fake embeddings and fake Notion pages. They never call LM Studio or the Notion API. They check redaction, the approval gate, the audit log, the note tools, and the web server (security checks, approvals, pending after restart, ingest jobs). The web tests start the server on a random port with temporary data.

## Release checklist

- [ ] Tests pass: `uv run pytest -q`.
- [ ] Real evals run and their results are committed in `evals/results/`.
- [ ] Check security advisories for LangGraph and LangChain before each release. This project pins `langgraph` and `langgraph-checkpoint-sqlite` directly. Check LangChain too if it appears in `uv.lock`.
- [ ] `docker compose build` succeeds and `docker compose run --rm agent --help` prints usage.
- [ ] `docker compose up web` serves http://localhost:8000.
