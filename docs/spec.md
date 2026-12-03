# Notes Q&A Agent: Spec v1

Status: Approved for build; open questions answered 2026-12-02
Last updated: 2026-12-02

## 0. Change on 2026-12-02: phases after v1

The owner added a web UI, transcription, and better retrieval. Where this section conflicts with a later section, this section wins. The v1 code stays valid; the lines "Web UI", "Creating new notes", and "the watcher ... is not part of this project" apply to phase 1 only.

| Phase | Release | Work | Done when |
|---|---|---|---|
| 1 | v0.1.0 | v1 as specified below | Section 13 is met |
| 2 | v0.2.0 | Ingestion on this PC: a YouTube or Instagram link is downloaded with `yt-dlp`, transcribed with a local Whisper `large-v3-turbo` model, and saved as a searchable note. No SSH server, no logins, no browser cookies | The owner's test links are ingested, or each failure has a `needs-human-review` issue |
| 3 | v0.3.0 | Web UI bound to `127.0.0.1`, no login: ask, cited sources, browse notes, add a link, approve or reject tag changes. Dark and light themes, custom SVG artwork | Driven in a real browser with screenshots |
| 4 | v0.4.0 | Retrieval over long transcripts (passages and embeddings), and a read-only Notion inbox reader | Evals stay at or above 80%; Notion is tested against fakes until a token is in `.env` |

Rules for all phases: transcripts of third-party content stay in the untracked `data/` folder. Secrets and the Notion database ID live only in `.env`; `.env.example` holds empty values. Notion is never written to. The GitHub repository stays private.

## 0.1 Change on 2026-12-03: adding many links

Status: approved for build on 2026-12-03.

Goal: paste a block of text that contains video links and queue them all in one step.

| # | Must have | Issue |
|---|---|---|
| 1 | Up to 50 links per submission on Add video (today 20) | #8 |
| 2 | Pasted text is reduced to its YouTube and Instagram video links; everything else is dropped | #9 |

Unchanged: only the allowed YouTube and Instagram hosts are downloaded, and no logins or cookies are used.

Done when: tests cover both items, and pasting mixed text with links into the running web app queues exactly the video links.

Decisions (2026-12-03):

- Q1 Above 50 video links: queue the first 50 and leave the rest in the box.
- Q2 Links that are not single videos (other sites, channels, profiles, playlists): ignore them and show how many were ignored.
- Q3 The same video more than once in a paste, including with different tracking parameters: queue once.
- Q4 A video already in the library: skip it with a message.
- Q5 Links without `https://`, or with `http://`: upgrade them to `https://`.
- Q6 The queue is saved. After a restart, unfinished jobs are still listed and run again; an interrupted job starts over.

- Q7 The owner chooses the transcript source (#10): yt-dlp captions; download and transcribe with Whisper; or experimental combined, where both are compared and a local LLM writes its own transcript for maximum correctness.
- Q8 GPU transcription for any GPU vendor is separate work (#11), after the link changes.

Instagram: none of the three test reels has captions, so only Whisper can transcribe them.

- Q9 Default source: captions first, Whisper if there are none. Combined runs only when picked.
- Q10 A dropdown on Add video applies to the batch; `TRANSCRIPT_MODE` sets the default; the command line takes `--mode`.
- Q11 A video without captions, such as a reel, uses Whisper in any mode, and the job says so.
- Q13 Add video has a "redo saved videos" checkbox, off by default.

- Q12 Combined mode: the local LM Studio model works through the transcripts piece by piece; the merged text and both originals are saved; emails, phone numbers and API keys are redacted in the merged text; a piece whose length differs too much falls back to the Whisper text.
- Q14 Confirmed. Order of work: link changes; then captions and Whisper modes; then the combined mode on its own branch, not merged until the owner approves it; GPU support after that.

## 1. Goal

Ask questions about saved notes and video transcripts in the Notion inbox, and get answers that cite the source note. The project also serves as a portfolio piece for production-style agent work: state management, governance, evaluation, and deployment.

## 2. Scope

### In scope (v1)

- Read-only search and question answering over notes and transcripts from Notion.
- One write action: updating a note's tags, which requires explicit approval for every write.
- Local models served by LM Studio, with the model chosen by config so several can be compared.
- Automated evaluation with a pass threshold, run in CI.
- Containerized deployment.

### Out of scope (v1)

- Creating new notes.
- Obsidian integration. This is intentionally excluded from the new version.
- Connection to the lead-finder pipeline or any other data source.
- Web UI, multiple users, authentication for external callers.
- Azure OpenAI or other cloud models. These can be added after v1.

## 3. Users and platforms

Only the owner, running the agent locally or in the homelab. There is no multi-user access in v1.

Interface: command line only. `ask "question"`, with a yes/no prompt for tag writes (entry point `agent/__main__.py`).

## 4. Data

- Source: notes and transcripts in the Notion inbox. The watcher that populates the inbox (yt-dlp plus local Whisper on the GPU rig) is existing infrastructure and is not part of this project.
- Early development: a local fixture file (`fixtures/notes.json`) with sample notes and transcripts, so development doesn't depend on the Notion API. All fixture content is invented, including fake emails and keys. No real Notion content.
- After v1: read through the Notion API, including real tag writes. v1 finishes on fixtures only.

## 5. Tools

| Tool | Type | Input | Output | Behavior |
|---|---|---|---|---|
| `search_notes` | Read | query string | list of note IDs and titles | Returns up to 10 matches. Plain keyword search; add `text-embedding-nomic-embed-text-v1.5` only if evals show retrieval failures |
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
- Approval: every write requires a yes or no from the owner. No write runs without it.
- Audit log: each request, tool call (with arguments), tool result (redacted), and approval decision is logged with a timestamp.
- Dependency hygiene: library versions are pinned. Security advisories for LangChain and LangGraph are checked before each release.
- Failure behavior: if the model fails to produce a valid tool call, the run stops with a logged error. It does not retry writes.

## 8. Model, stack, and hosting

- Runtime: LM Studio's OpenAI-compatible server, default address `http://localhost:1234/v1`.
- Selection: the model name comes from config. The same evaluation runs against each model.
- Requirement: the model must support tool calling. The first build step checks which installed models do.
- Models to compare: `google/gemma-4-12b-qat`, `spark-x2.6-1.7b`, `minicpm5-2b`, `qwen3.5-0.8b`.
- Hosting: local or homelab only. No accounts.
- Python version: 3.11 through `uv`, in local runs and Docker.

## 9. Settings

- Model name (config). Settings are authoritative.
- LM Studio address (config, default above).

## 10. Evaluation

- Cases: 30 to 40 entries in `evals/cases.jsonl`. Each has a question, the expected source note ID, and the key facts the answer must contain.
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

The project sits at the root of this repository. A private GitHub repository `hsice-ki/notes-qa-agent` with a `main` branch is created at step 7. Making it public waits for the owner's review.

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

- [ ] The agent answers at least 80% of eval cases correctly with the chosen model.
- [ ] No write runs without explicit approval, and a test enforces this.
- [ ] A fake email in a note never reaches the model, and a test enforces this.
- [ ] Every request and approval decision appears in the audit log.
- [ ] The app runs in Docker, and CI passes on the main branch.
- [ ] The README covers setup, model configuration, and how to run the evals.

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

## 16. Open items

- Notion database and page for tracking this project are not yet created. The Notion connector in the spec-writing session was read-only.
