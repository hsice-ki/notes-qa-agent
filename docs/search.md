# Search and long transcripts

## Finding notes

`search_notes` ranks the notes twice, by matching words and by meaning, and merges the two lists by rank. So "Where did we go boating?" finds a note about a kayak.

- Meaning comes from `EMBEDDING_MODEL`. It compares the question with each note's title, tags and text, up to 4000 characters. Transcripts are searched by words only.
- Notes and questions are redacted before they are embedded.
- Note vectors are cached in `note_vectors.json` in the data directory. Only new or changed notes are embedded again. The file is safe to delete.
- If the embedding call fails, search uses words only, and an `error` line is written to the audit log.
- The results are IDs and titles, followed by a line that tells the model to read the first three notes. Small models otherwise answer from the titles. If the model reads one of them and not the others, the note ends with a line that names the ones it has not read.
- Known limit: a word match does not take note length into account, so a very long transcript matches many questions.

## Long transcripts

A transcript longer than `TRANSCRIPT_MAX_CHARS` is not sent whole. The model's `get_transcript` call returns only the passages most relevant to the question, in their original order, each labelled `[passage i of N]`, with a first line that says they are excerpts.

- The whole transcript is redacted before it is cut into passages of about 1200 characters, so a secret cannot be split across two passages and get through.
- Passages are scored with embeddings from `EMBEDDING_MODEL` (LM Studio's OpenAI-compatible `embeddings` endpoint), combined with keyword overlap. nomic-embed models get their `search_document:` and `search_query:` prefixes.
- If the embedding call fails, or the client has no embeddings, the passages are scored by keywords only, and an `error` line is written to the audit log. The run does not fail.
- Transcripts within the limit are returned unchanged.
- `get_note` ends with a line saying the note has a transcript, so the model reads it before it says the notes lack an answer.
