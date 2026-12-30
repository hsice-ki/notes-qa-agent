# Add a video

`ingest` saves a YouTube or Instagram video as a searchable note and writes it to `notes.json`. The transcript comes from one of two sources, chosen by `TRANSCRIPT_MODE` or by `--mode`:

- `captions` (the default): reads the video's own captions with `yt-dlp`, without downloading audio. It prefers uploaded captions in the video's language, then automatic captions in the language the video is spoken in. Machine translations are never used. If the video has no usable captions (Instagram reels usually have none), it falls back to Whisper and says so.
- `whisper`: downloads the audio with `yt-dlp` and transcribes it with a local Whisper model.

```
uv run python -m agent ingest --mode captions "https://youtu.be/VIDEO_ID"
uv run python -m agent ingest --mode whisper "https://www.instagram.com/reel/CODE/"
```

```
docker compose run --rm agent ingest "https://youtu.be/VIDEO_ID" "https://www.instagram.com/reel/CODE/"
```

- Only `https` links to `youtube.com`, `youtu.be`, `instagram.com` and their `www.`/`m.` names are accepted. Playlists are not downloaded.
- The web UI's Add video screen has a "Transcript source" dropdown that applies to the whole batch. It starts on the `TRANSCRIPT_MODE` setting.
- The web UI's Add video screen takes pasted text. It finds every single-video link in it (`/watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, `/reel/`, `/reels/`, `/p/`, `/tv/`, and `instagram.com/USER/reel/`), queues up to 50 new videos per submission, and leaves the rest in the box. Channels, playlists and other sites are ignored and counted.
- A video that is already saved is skipped, with a link to its note. Tick "Redo saved videos" to replace those notes. The note ID and tags are kept, whatever URL form was saved.
- The first Whisper transcript downloads the Whisper model, about 1.6 GB. It is saved in the data volume, so later runs do not download it again. Use a fast connection for the first run.
- Ingesting the same link again replaces the transcript and description and keeps the note ID and tags.
- Each link prints `note-NNN  title` and `  transcript: <source>` on success, for example `captions (automatic)` or `whisper`. A failed link prints an error and the rest still run. The command exits with 1 if any link failed.
- Each note header records its source on the third line, after `Uploader:`: `Transcript: captions (uploaded)`, `Transcript: captions (automatic)` or `Transcript: whisper`.
- No cookies or logins are used, so private or login-only videos fail.
