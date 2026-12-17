<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)"
            srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo.svg" alt="libertati" width="254">
  </picture>
</p>

<p align="center">
  The class clown of your Telegram group chat.
</p>

<p align="center">
  <a href="#installation">
    <img src="docs/images/badge-python.svg" alt="Python"></a>
  <a href="#first-chat">
    <img src="docs/images/badge-telegram.svg" alt="Telegram"></a>
  <a href="#license">
    <img src="docs/images/badge-license.svg" alt="AGPL-3.0"></a>
</p>

<p align="center">
  <a href="#installation">Install</a> ·
  <a href="#first-chat">First chat</a> ·
  <a href="#memory">Memory</a> ·
  <a href="#console">Console</a>
</p>

libertati is a Telegram bot for group chats. Mention it when the
conversation needs a punchline. It can pick up a running joke, react
with a sticker or let a perfectly good joke stand.

**All approved chats share one context.** A detail from one chat can
influence a reply in another. Use one instance per trusted group.

## Installation

You'll need [uv](https://docs.astral.sh/uv/), Python 3.12 or newer,
a Telegram bot token and a model provider with a Responses API.
Install FFmpeg for media descriptions.

```sh
git clone https://github.com/keyclicker/libertati.git
cd libertati
cp .env.example .env
```

Set `LIBERTATI_BOT_TOKEN` and `LIBERTATI_API_KEY` in `.env`.
Review the provider, models and timezone in `settings.toml`. Set
`media_model` and `transcribe_model` to empty strings if you want
text only. Then start the bot.

```sh
uv run libertati
```

For Docker, use `docker compose up -d --build` instead. Both setups
store state in `data/`.

See [configuration](docs/reference.md#configuration) for overrides
and [Docker](docs/reference.md#docker) for the container setup.

## First chat

1. Send the bot a private message. It will register the chat and wait.
2. Find the chat in `data/chats.toml` and change its entry to `true`.
3. Send a made-up commit message and ask the bot to roast it.

Approval changes take effect immediately. In a group, mention the bot or
reply to one of its messages. Other messages it received can accompany
the next turn as context.

## Memory

SQLite stores incoming messages, including messages from unapproved
chats. Approval controls what reaches the agent. The configured models
can receive chat context and, when enabled, media for analysis.

During idle periods the agent can review notes and update the Markdown
files under `data/memory/`. Treat the whole `data/` directory as private.

## Console

In another terminal, run `uv run libertati-spy` to follow events, tool
calls and model usage. Press <kbd>/</kbd> to search the history,
<kbd>d</kbd> to inspect a dream session and <kbd>q</kbd> to quit.

The [reference](docs/reference.md) covers tools, storage, development
and [console controls](docs/reference.md#console-controls).

## License

[AGPL-3.0-only][license].

[license]: LICENSE
