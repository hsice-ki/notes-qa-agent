# Sync the Notion inbox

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
- The automated tests use fake pages. The mapping was also checked once against the real Notion API with a small database, so check the first few notes from your own before you rely on the result.
