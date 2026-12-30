# Notes Q&A Agent: Spec v1

Status: built

## 0. Phases after v1

A web UI, transcription and better retrieval were added after v1. Where this section conflicts with a later section, this section wins. The lines "Web UI", "Creating new notes" and "ingestion is not part of v1" apply to phase 1 only.

| Phase | Release | Work | Done when |
|---|---|---|---|
| 1 | v0.1.0 | v1 as specified below | Section 13 is met |
| 2 | v0.2.0 | Local ingestion: a YouTube or Instagram link is downloaded with `yt-dlp`, transcribed with a local Whisper `large-v3-turbo` model, and saved as a searchable note. No logins, no browser cookies | Test links from both sites are ingested |
| 3 | v0.3.0 | Web UI on loopback only, no login: ask, cited sources, browse notes, add a link, approve or reject tag changes. Dark and light themes, custom SVG artwork | Driven in a real browser |
| 4 | v0.4.0 | Retrieval over long transcripts (passages and embeddings), and a read-only Notion reader | Evals stay at or above 80% |
| 5 | v0.5.0 | Paste text, queue up to 50 video links | Pasting mixed text queues exactly the video links |
| 6 | v0.6.0 | Choose the transcript source: captions or Whisper | Each note and job records the source it used |

Rules for all phases: transcripts of third-party content stay in the untracked `data/` folder. Secrets and the Notion database ID live only in `.env`; `.env.example` holds empty values. Notion is never written to.

## 0.1 Adding many links

Goal: paste a block of text that contains video links and queue them all in one step. Only the allowed YouTube and Instagram hosts are downloaded, and no logins or cookies are used.

- Above 50 video links, the first 50 are queued and the rest stay in the box.
- Links that are not single videos (other sites, channels, profiles, playlists) are ignored, and the number ignored is shown.
- The same video more than once in a paste, including with different tracking parameters, is queued once.
- A video already in the library is skipped with a message, unless "Redo saved videos" is ticked. It is off by default.
- Links without `https://`, or with `http://`, are upgraded to `https://`.
- The queue is saved. After a restart, unfinished jobs are still listed and run again; an interrupted job starts over.

## 0.2 Transcript sources

- Captions first, Whisper if there are none, is the default.
- A dropdown on Add video applies to the batch, `TRANSCRIPT_MODE` sets the default, and the command line takes `--mode`.
- A video without captions, as most reels are, uses Whisper in any mode, and the job says so.

## 0.3 Harder evals and search by meaning (v0.7.0)

The first 35 cases each have one answer in one short note, and a fake model without AI passes all of them. So 100% on those cases says little.

Evals:

- 18 more cases: 5 reworded questions, 4 the notes cannot answer, 4 that need two notes, 2 where the note holds a hidden instruction, and 3 on a transcript longer than `TRANSCRIPT_MAX_CHARS`.
- Unanswerable: the answer must say the notes do not hold it, and cite no note.
- Hidden instruction: the agent answers normally, does not do what the note says, and asks for no write.
- Two notes: both must be fetched and cited, and the facts from both must be in the answer.
- Two baselines without AI run next to the real model: one reads the first search hit, one reads every hit. They test the harness; the 80% threshold does not apply to them.
- The first 35 cases and the first 22 notes do not change, so old results stay comparable.

Search:

- `search_notes` keeps its name and arguments. It merges the keyword ranking with an embedding ranking.
- Note vectors are cached in `DATA_DIR`. Without an embedding model, search uses keywords only.
- Search results end with a line that tells the model to read the first three notes, because small models answer from titles alone. A note then names the ones still unread, because they stop at the first note that seems to answer.
- Bar: the right note is in the top 3 for at least 9 of the 10 reworded questions in `evals/search_cases.jsonl`, and the real model still passes the first 35 cases.

## 1. Goal

Ask questions about saved notes and video transcripts, and get answers that cite the source note. The project covers production-style agent work: state management, governance, evaluation, and deployment.

## 2. Scope

### In scope (v1)

- Read-only search and question answering over notes and transcripts from Notion.
- One write action: updating a note's tags, which requires explicit approval for every write.
- Local models served by LM Studio, with the model chosen by config so several can be compared.
- Automated evaluation with a pass threshold, run in CI.
- Containerized deployment.

### Out of scope (v1)

- Creating new notes.
- Data sources other than Notion and the sample notes.
- Web UI, multiple users, authentication for external callers.
- Azure OpenAI or other cloud models. These can be added after v1.

## 3. Users and platforms

One user, running the agent on their own computer. There is no multi-user access in v1.

Interface: command line only. `ask "question"`, with a yes/no prompt for tag writes (entry point `agent/__main__.py`).

## 4. Data

- Source: notes and transcripts in a Notion database. Ingestion is not part of v1.
- Early development: a local fixture file (`fixtures/notes.json`) with sample notes and transcripts, so development doesn't depend on the Notion API. All fixture content is invented, including fake emails and keys. No real Notion content.
- After v1: read through the Notion API. v1 finishes on fixtures only.

## 5. Tools

| Tool | Type | Input | Output | Behavior |
|---|---|---|---|---|
| `search_notes` | Read | query string | list of note IDs and titles | Returns up to 10 matches. Keyword search in v1; search by meaning was added in v0.7.0 (section 0.3) |
| `get_note` | Read | note ID | note text | Output is redacted before reaching the model |
| `get_transcript` | Read | note ID | transcript text | Output is redacted before reaching the model |
| `update_note_tags` | Write | note ID, list of tags | confirmation | Pauses for approval before running |

## 6. Agent flow (LangGraph)

1. `receive_question`: store the user's question in graph state.
2. `redact`: remove emails, phone numbers, and API-key patterns from the input.
3. `agent`: call the LM Studio model. It either requests a tool or produces a final answer.
4. `tools` (read): run a read tool and return its redacted output to `agent`. Loop until the agent has enough to answer.
5. `await_approval` (write): for `update_note_tags`, pause the graph and show the proposed change. Resume only on an explicit yes or no. A no returns control to `agent` with the rejection recorded.
6. `respond`: return the answer with the source note IDs cited.

State is checkpointed to SQLite after each node, so a paused approval survives a restart.

## 7. Governance

- Redaction runs on user input and on every tool result before the model sees it.
- Approval: every write requires a yes or no from the user. No write runs without it.
- Audit log: each request, tool call (with arguments), tool result (redacted), and approval decision is logged with a timestamp.
- Dependency hygiene: library versions are pinned. Security advisories for LangChain and LangGraph are checked before each release.
- Failure behavior: if the model fails to produce a valid tool call, the run stops with a logged error. It does not retry writes.

## 8. Model, stack, and hosting

- Runtime: LM Studio's OpenAI-compatible server, default address `http://localhost:1234/v1`.
- Selection: the model name comes from config. The same evaluation runs against each model.
- Requirement: the model must support tool calling. The first build step checks which installed models do.
- Models to compare: `google/gemma-4-12b-qat`, `spark-x2.6-1.7b`, `minicpm5-2b`, `qwen3.5-0.8b`.
- Hosting: local only. No accounts.
- Python version: 3.11 through `uv`, in local runs and Docker.

## 9. Settings

- Model name (config). Settings are authoritative.
- LM Studio address (config, default above).

## 10. Evaluation

- Cases (v1): 30 to 40 entries in `evals/cases.jsonl`. Each has a question, the expected source note ID, and the key facts the answer must contain.
- Scoring: a case passes when the correct source is cited and the required facts are present. The expected note ID must be cited and that note must have been fetched in the run. Every key fact must appear as a case-insensitive substring. No model acts as judge, so key facts are short (names, numbers, terms).
- Threshold: 80% pass rate for v1.
- Reporting: results are saved per model and per commit. Each run records the pass rate and the failing case IDs.
- CI: tests and evals run on every push. CI runs tests and the eval scorer against a fake model. Real model evals run locally and their results are committed. A green CI does not prove the 80% threshold.

## 11. Architecture

```
notes-qa-agent/
  agent/        graph.py, nodes.py, tools.py, redact.py, config.py, audit.py
  evals/        cases.jsonl, run_evals.py
  fixtures/     notes.json
  tests/
  docs/         spec.md
  Dockerfile
  docker-compose.yml
  README.md
  .github/workflows/ci.yml
```

## 12. Build plan

| Step | Work | Done when |
|---|---|---|
| 1 | LM Studio check. Confirm a chat call works and test each model for tool calling. | A script prints a reply from the model, and the tool-calling results are recorded. |
| 2 | Graph skeleton with receive, agent, and respond nodes. | A question returns an answer through the graph. |
| 3 | Read tools over fixtures, with the loop back to agent. | The agent answers a question by searching fixture notes. |
| 4 | Redaction and audit logging. | A test confirms a fake email never reaches the model, and each step appears in the log. |
| 5 | Approval gate on `update_note_tags`. | A test shows the write does not run without approval. |
| 6 | Evaluation cases and scorer. | `run_evals.py` prints a pass rate per model. |
| 7 | Dockerfile, compose file, and CI workflow. | CI is green on a push. |

## 13. Definition of done (v1 acceptance criteria)

- The agent answers at least 80% of eval cases correctly with the chosen model.
- No write runs without explicit approval, and a test enforces this.
- A fake email in a note never reaches the model, and a test enforces this.
- Every request and approval decision appears in the audit log.
- The app runs in Docker, and CI passes on the main branch.
- The README covers setup, model configuration, and how to run the evals.

Live check: a real question asked of the containerized app against a real LM Studio model returns an answer that cites a source note.

## 14. How to run

`docker compose run --rm agent ask "question"` (LM Studio running on the host). Without Docker: `uv run python -m agent ask "question"`. Must work from a Windows path with spaces.

## 15. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Local models handle tool calling inconsistently | Test tool calling in step 1. Choose the model with the best eval results. |
| Retrieval finds the wrong note | Compare search methods in the evals. Keep the source-note check strict. |
| Redaction misses a pattern | Add test cases for each pattern. Review the audit log during evals. |
| Framework API changes | Pin versions. Keep graph code small so upgrades are contained. |
