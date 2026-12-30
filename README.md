# Notes Q&A Agent

An agent that answers questions from your saved notes and video transcripts, and cites the note each answer came from. It runs a local model through LM Studio, with a web UI and a command line.

![The web UI answers "Where did we go boating?" from a kayak note, opens the cited note, answers a question that needs two notes, and shows the library and the Add video page](docs/demo.gif)

*Recorded with `google/gemma-4-12b-qat` on the sample notes. The wait for the model is cut.*

## What it does

- **Answers with sources.** It searches your notes by keyword and by meaning, reads the ones that match, and cites them.
- **Runs locally.** The model, the embeddings and the Whisper transcription all run on your own computer.
- **Asks before it writes.** Its only write is changing a note's tags. That pauses until you approve it, even across a restart.
- **Redacts first.** Emails, phone numbers and API-key patterns are removed before the model sees a note or a question.
- **Keeps an audit log.** Every request, tool call, approval and answer is recorded.
- **Adds videos.** It saves YouTube and Instagram videos as searchable notes, from captions or with Whisper.
- **Is evaluated.** 53 cases, including reworded questions, unanswerable questions and notes with hidden instructions.

## How it works

The agent is a LangGraph graph. Its state is saved to SQLite after each step.

```mermaid
flowchart TD
    Q([Question]) --> receive_question --> redact --> agent
    agent -->|search or read| tools
    tools -->|redacted result| agent
    agent -->|final answer| respond --> A([Answer with cited notes])
    agent -->|change tags| await_approval{await_approval}
    await_approval -->|you say yes or no| agent
```

An invalid tool call or an 11th model call stops the run with a logged error.

## How to run

You need Docker and [LM Studio](https://lmstudio.ai), with its server running on port 1234 and two models downloaded: `google/gemma-4-12b-qat` and `text-embedding-nomic-embed-text-v1.5`.

```
git clone https://github.com/hsice-ki/notes-qa-agent.git
cd notes-qa-agent
docker compose up web
```

Then open http://localhost:8000. It starts with invented sample notes. [Setup](docs/setup.md) covers the command line, running without Docker, and connection problems.

## Eval results

| | First 35 cases | 18 harder cases |
|---|---|---|
| `google/gemma-4-12b-qat` (default) | 35/35 | 18/18 |
| No AI, reads every search hit | 35/35 | 10/18 |
| No AI, reads the first search hit | 34/35 | 4/18 |

The first 35 cases are easy enough to pass without AI, which is why the harder ones exist. [Evals](docs/evals.md) has the scoring rules, how much a score moves between runs, and the results for smaller models.

## Documentation

| Page | Covers |
|---|---|
| [Setup](docs/setup.md) | Install, Docker, command line |
| [Settings](docs/settings.md) | Every environment variable |
| [Add a video](docs/add-video.md) | Links, captions, Whisper |
| [Notion](docs/notion.md) | Read-only sync from a Notion database |
| [Search and long transcripts](docs/search.md) | How notes and passages are found |
| [Web UI](docs/web-ui.md) | Server behavior and security checks |
| [Approval and audit log](docs/approval-and-audit.md) | Tag changes, resuming, data files |
| [Evals](docs/evals.md) | Cases, scoring, results |
| [Development](docs/development.md) | Tests and release checklist |
| [Limits](docs/limits.md) | What it does not do |
| [Specification](docs/spec.md) | Design decisions |

## License

[MIT](LICENSE)
