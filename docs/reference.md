# libertati reference

libertati runs one persistent agent loop. Messages addressed to the bot
in approved chats, timers and heartbeats share a context timeline.
The model decides whether, where and when to reply. It must call
`send_message` to send text. Plain assistant output stays private.

## How it works

- **Single brain** (`agent.py`): events queue up and are processed one
  batch at a time on the OpenAI Responses API; the full context history
  is persisted append-only in SQLite, with a capped tail window sent to
  the model. The model/tool round engine itself lives in `loop.py` and
  is shared with the dreaming loop.
- **Tools** (`tools.py`): the only way the agent acts. Messaging
  (`send_message`, `send_sticker`, `forward_message`, `react`,
  `edit_message`, `delete_message`, `list_stickers`), alarms for its
  future self (`schedule_wakeup`, `list_wakeups`, `cancel_wakeup`),
  reading its own history (`list_chats`, `get_chat_info`,
  `list_chat_speakers`, `list_topics`, `get_recent_messages`,
  `get_unread_messages_count`, `get_message_thread`,
  `search_messages`), looking at media (`look_at_media`, which also answers a
  question about one file), memory
  (`remember`, `recall`, `summarize_memory`) and `dream`. Every
  chat-scoped tool is checked against the approval registry before it
  runs.
- **Eyes and ears** (`media.py`): a picture, sticker, gif or video is
  described in a sentence or two by a cheap vision model, and
  transcripts then read `<sticker: a cat knocking a mug off a table>`
  instead of `<sticker>`. Nothing binary ever enters the agent's
  context. Gifs and videos are handled as a few frames tiled into one
  image, so a plain vision model is enough — no native video input.
  Voice messages go to a speech-to-text model instead. Descriptions are
  keyed by Telegram's `file_unique_id`, so the sticker a group spams all
  day is paid for once; the describer runs on the same endpoint and key
  as the agent itself. Nothing binary touches disk either: a file is
  downloaded into an anonymous file in memory, read from there by ffmpeg
  and sent to the model as bytes, and what survives a look is the text
  in the database — a second
  look fetches the file from Telegram again. A file the model refuses to
  look at is remembered and never downloaded or sent again. Media that
  arrives while nobody is addressing the bot
  is described in the background, so the note is ready by the time that
  message rides along with a later event. Off until `media_model` is
  set (`media_model` / `transcribe_model`).
- **Dreaming** (`dream.py`): after a stretch of idleness — or when the
  agent calls `dream` itself — the waking loop pauses and a
  differently-prompted loop runs one long offline session. It wanders
  with read-only and web tools, writes a reflection into `DREAMS.md`,
  folds `INBOX.md` into a rewritten `MEMORY.md`, updates `HABITS.md`,
  and may revise `SOUL.md`. The viewer reads `dream_context`. The agent
  only gets the summary in a `[dream ended …]` event when it wakes.
  The budget covers 24 hours.
- **Wiring** (`bot.py`): aiogram handlers persist messages before
  checking approval. In approved groups, mentions and replies trigger
  turns. Each event carries recent unseen context and the message
  being replied to. Background
  loops deliver due wakeups, periodic heartbeat status digests, and
  hand the agent over to a dream.
- **Storage** (`db.py`): SQLite (WAL) through SQLAlchemy, with full raw
  Telegram payloads, append-only model context (waking and dreaming
  kept apart), and exact API token/cache usage per turn or dream. The
  schema is managed by Alembic and upgraded automatically at startup.
- **Mind** (`memory.py`): five markdown files under `data/memory/`,
  editable by hand at any time. `SOUL.md` is the personality and
  `HABITS.md` the behaviour learned from experience; both are re-read
  and attached to the instructions every turn, and only a dream writes
  them. `INBOX.md` is where the `remember` tool drops raw dated facts.
  `MEMORY.md` is the curated long-term store the `recall` tool answers
  questions from with a one-shot extraction call (it is never inlined
  into the agent's context) — only a dream rewrites it. `DREAMS.md` is
  the dream journal. Every soul rewrite is snapshotted under `soul/`
  first; memory and habits are replaced in place, and the text of each
  rewrite stays in the dream's `dream_context` trace.
- **Prompts** (`prompts.toml`): user-editable agent, roleplay,
  web-search, dream and memory-helper instructions loaded at startup.

## Configuration

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+, plus
`ffmpeg` on PATH if you turn media descriptions on.

```sh
cp .env.example .env      # fill in bot token + API key
$EDITOR settings.toml     # model, timezone, heartbeat, persona
uv run libertati
```

Chat approval defaults on. First message from a chat creates a `false`
entry in `data/chats.toml`; review it, flip that entry to `true`, then
send another message. Disable `chat_approval` only when every Telegram
user who can reach the bot belongs to one trusted group.

`settings.toml` carries every non-secret setting explicitly, grouped by
area — nothing is hidden in code defaults. Use a provider with a Responses API
and set `base_url` and `model` there. Override individual settings with
`LIBERTATI_*` environment variables.

## Docker

```sh
docker compose up -d --build
```

The compose file bind-mounts `./settings.toml` (read-only) and `./data`
(SQLite), and runs hardened: read-only rootfs, no capabilities, non-root.

## Development

```sh
uv run ruff check .       # lint (incl. docstring rules)
uv run ty check           # type check
uv run pytest             # tests
uv run libertati-spy      # live full-screen view of the agent's context
```

## Console controls

`libertati-spy` tails the context table as it is written. Every item is
laid out by kind: chat events split into chat, speaker and text, tool
calls list their arguments (long ones as their own block), a
`get_recent_messages` result reads as one row per message rather than as
a JSON dump, and a web search lists the queries it ran. Anything that
does not fit its shape falls back to the plain body. Navigation is
vim-like: `j`/`k` and `ctrl+e`/`ctrl+y` by line, `ctrl+d`/`ctrl+u` by
half a screen, `ctrl+f`/`ctrl+b` by screen, `g`/`G` for the ends,
`/`, `?`, `n`, `N` to search (smartcase, highlighted), `f` to un-truncate
long bodies, `i`/`I` to instruct the agent, `q` to quit. Older history
pages in as you scroll up. Text wraps at 80 columns on a wider terminal;
`--wrap` moves that limit, `--wrap 0` uses the full width.

Search covers the whole stored context, not the part currently on
screen: the pattern is indexed occurrence by occurrence out of the
database, `n`/`N` step through those occurrences (paging history in when
the next one is older than what is loaded), the hit under the cursor is
underlined apart from the other highlights, and the status line counts
your position (`match 4/109`). A body long enough to be truncated is
shown in full when the pattern matched inside it, and a wrap around the
ends says so the way vim does.

`i` posts an instruction to the agent — steering rather than a chat
message: it arrives as an event that says it came from the console you
run it from and outranks what anyone asks in a chat, and it is never
answered on Telegram unless it says to send something. `i` waits for
whatever the agent is doing to finish; `I` interrupts it at the next
round, so a turn already three tool calls deep can be redirected instead
of waited out. `ctrl+t` switches between the two while typing. The
instruction goes into the `steering` table — the one thing the viewer
writes — and the bot process picks it up from there within seconds; you
see it land as an event in this same view. A dream has no round to
interrupt, so one posted while the agent sleeps waits for it to wake,
and the status line says which dream it is waiting on.

`d` switches to a dream's context and back. While you are at the bottom
and have not pressed `d`, a starting dream is followed on its own and let
go again on waking, so leaving the viewer open shows the dream as it
happens. `uv run libertati-spy --dream 3` reopens a past dream.

The status shows authoritative input/cache counts from the latest API
call next to the projected size of the next one — that projection is the
last measured input plus an estimate of everything appended since, so
the instructions/tool overhead comes from real numbers rather than a
guess. Per-item counts are estimated from byte length (scaled for JSON
framing, multi-byte text and base64 reasoning blobs), not tokenized.
