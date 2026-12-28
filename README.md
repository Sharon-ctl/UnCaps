# UnCaps

A clean, lightweight, production-ready Discord AI chatbot written in Python 3.

UnCaps keeps things simple for users — just `@mention` it, reply to it, DM it, or run `/ask` — while handling the real-world reliability work under the hood: automatic multi-provider free-tier fallback, retries with backoff, circuit breaking, per-user rate limiting, bounded conversation memory, secret redaction, and code-block-safe message splitting.

---

## Features

- **Simple chat UX:** Responds to `@mentions`, replies to its messages, DMs, and `/ask`.
- **Hands-free conversation detection (no `@` or `/` spam!):** Just call it by name (`"hey uncaps ..."`), continue chatting naturally during its active follow-up window (`smart` mode), or toggle a dedicated channel to always-on with `/autochat on`.
- **Slash commands:** `/ask`, `/autochat`, `/profile`, `/avatar`, `/remember`, `/memories`, `/forget`, `/vibe`, `/reset`, `/status`, `/ping`.
- **Server, profile & avatar awareness:** Reads live server info, channels (permission-safe), roles, online/idle/dnd/offline presence counts, activities/Spotify, user profiles, and high-res avatars (attached as Discord embeds when requested).
- **Persistent evolving memory (SQLite):** Automatically saves genuinely important facts, preferences, inside jokes, server lore, and standout chats (zero extra API calls via hidden inline `[[MEM ...]]` tags), tracks per-user & per-server vibe/topic patterns, and detects jokes, sarcasm, banter, serious moments, and coding questions so UnCaps reads the room.
- **Multi-provider free-tier fallback:** Uses any OpenAI-compatible API — fill in one key or several (`cerebras`, `gemini`, `groq`, `openrouter`, or a `custom` endpoint like local **Ollama**). If a provider hits a `429` rate limit or outage, UnCaps automatically cools it down and fails over to the next healthy provider.
- **Production hardening:**
  - Strict validated `.env` config (`pydantic-settings`) — refuses to start with clear error messages if placeholders remain.
  - Automatic secret redaction in console and JSON logs.
  - Exponential backoff + jitter retries with `Retry-After` handling.
  - Per-provider circuit breaker (and automatic disable on `401`/`403` bad keys).
  - Bounded LRU conversation memory with TTL expiry and character-budget trimming.
  - Per-user sliding-window rate limiting and global concurrency semaphore.
  - Safe `AllowedMentions.none()` on every reply (no `@everyone` / `@here` ping abuse).
  - Code-block-aware splitting for Discord's 2,000-character message limit.
  - Graceful `SIGINT`/`SIGTERM` shutdown and hardened non-root Docker setup.

---

## Quick Start

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure `.env`

`.env` is already created locally with placeholders and ignored by git (`.gitignore`). If you ever clone fresh, run:

```bash
cp .env.example .env
```

Fill in:
- `DISCORD_TOKEN` (required)
- **At least one** free AI provider key (`CEREBRAS_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `CUSTOM_BASE_URL` + `CUSTOM_MODEL`).

> **Never commit `.env` to git.** Only `.env.example` belongs in your repository.

### 3. Run the bot

```bash
python -m uncaps
```

Or run with Docker Compose:

```bash
docker compose up -d --build
```

---

## How to Get Your Discord Bot Token

1. Go to the [Discord Developer Portal](https://discord.com/developers/applications) and click **New Application** (name it `UnCaps`).
2. Open **Bot** in the left sidebar:
   - Click **Reset Token** and copy the token into `DISCORD_TOKEN=` in `.env`.
   - Scroll down to **Privileged Gateway Intents** and enable **Message Content Intent** (required so the bot can read messages mentioning it).
   - Click **Save Changes**.
3. Open **OAuth2 -> URL Generator**:
   - Check scopes: `bot` and `applications.commands`.
   - Check bot permissions: `Send Messages`, `Send Messages in Threads`, `Read Message History`, `View Channels`.
   - Open the generated URL in your browser to invite UnCaps to your server.
4. *(Optional, recommended while testing)* Enable **Developer Mode** in Discord (`Settings -> Advanced`), right-click your server -> **Copy Server ID**, and paste it into `DISCORD_GUILD_ID=` in `.env` so slash commands sync instantaneously instead of waiting up to an hour.

---

## Best Free AI API Keys (and the Fallback Strategy)

No hosted cloud AI provider is literally 100% unlimited for free, but **stacking 2–4 free tiers** inside UnCaps gives you generous daily capacity with automatic failover — and running **Ollama** locally has truly no API limits at all.

| Priority | Provider | Where to Get Key | Default Model | Free Tier Highlights |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Cerebras** | [cloud.cerebras.ai](https://cloud.cerebras.ai/) | `gpt-oss-120b` | Very fast inference, generous free daily token quota (~1M tokens/day), no credit card |
| 2 | **Google Gemini** | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | `gemini-3.5-flash-lite` | Generous free tier on Flash / Flash-Lite models, huge context window, no credit card *(note: free-tier prompts may be used by Google to improve models)* |
| 3 | **Groq** | [console.groq.com/keys](https://console.groq.com/keys) | `openai/gpt-oss-120b` | Ultra-fast LPU responses, no credit card (tighter per-minute/day caps: ~10 RPM / 100 RPD) |
| 4 | **OpenRouter** | [openrouter.ai/keys](https://openrouter.ai/keys) | `openrouter/free` | One key routes across a rotating pool of free models (50 req/day free; 1,000 req/day if account holds $10 credit) |
| 5 | **Custom / Ollama** | [ollama.com](https://ollama.com/) | *(your local model)* | **Truly unlimited & private** — runs on your own machine/VPS |

> Provider free-tier limits and model IDs change periodically; check each provider's dashboard for current quotas and update `*_MODEL` in `.env` anytime without editing code.

**Ollama example in `.env`:**

```env
CUSTOM_BASE_URL=http://localhost:11434/v1
CUSTOM_API_KEY=ollama
CUSTOM_MODEL=llama3.2
AI_PROVIDER_ORDER=custom,cerebras,gemini,groq,openrouter
```

---

## Commands

| Command | Description |
| :--- | :--- |
| `@UnCaps <message>` or `uncaps <message>` | Chat naturally in any allowed channel (opens a follow-up window so you don't need `@` on every message!) |
| Reply to UnCaps | Continue the conversation directly |
| DM UnCaps | Private chat (disable with `ALLOW_DMS=false`) |
| `/autochat [smart\|on\|off]` | Check or set per-channel hands-free chat mode (persisted in SQLite) |
| `/join` | Join your current voice channel (auto-enables VC text chat & live listening when configured) |
| `/leave` | Disconnect from the voice channel |
| `/vcstatus` | Check VC connection, wake words, and live audio/STT stack readiness |
| `/ask <prompt> [private]` | Ask a question via slash command (optionally ephemeral) |
| `/profile [user]` | Show a rich user profile embed (status, activity, roles, vibe, saved notes) |
| `/avatar [user]` | Show a user's high-resolution avatar embed |
| `/remember <fact> [kind] [user]` | Save an important fact, preference, inside joke, or lore note |
| `/memories [user]` | View saved long-term memories for the server or a user |
| `/forget <memory_id>` | Delete a saved memory by ID |
| `/vibe` | See what UnCaps has learned about the server's vibe, topics, and jokes |
| `/reset` | Clear short-term conversation memory for the current channel or DM |
| `/status` | Show uptime, latency, memory stats, intents, and AI provider health |
| `/ping` | Check Discord gateway latency |

---

## Optional Live Voice-to-Text Listening Setup

UnCaps **joins/leaves VCs and responds hands-free in the VC's built-in text chat** immediately via `/join`, `/leave`, or natural chat (*"join my vc"*, *"leave vc"*).

To also enable live **spoken wake-word listening** (`"Hey UnCaps"`, `"UnCaps"`, `"AI"` -> transcribed via Groq's free `whisper-large-v3-turbo` using your existing `GROQ_API_KEY`):

```bash
sudo apt install libopus0
pip install -e ".[voice]"
```

Run `/vcstatus` inside Discord to verify every piece of the audio stack (`PyNaCl`, `libopus`, `voice-recv`, `davey` for Discord DAVE E2EE decryption, and `STT`).

> **Note on Discord DAVE E2EE:** Discord enforces end-to-end encrypted voice (DAVE/MLS). If `voice-recv` on your host doesn't yet decrypt DAVE payloads cleanly, UnCaps detects missing `davey` and safely stays in VC text-chat mode instead of feeding encrypted noise to Whisper.

---

## Development & Testing

```bash
pytest
ruff check src tests
```

---

## Troubleshooting

- **`DISCORD_TOKEN is missing or still set to a placeholder`** — Edit `.env` and replace `your_discord_bot_token_here` with the real token from Discord Developer Portal.
- **`Message Content Intent is not enabled`** — Enable **Message Content Intent** under **Bot -> Privileged Gateway Intents** in the Discord Developer Portal.
- **Slash commands don't appear immediately** — Set `DISCORD_GUILD_ID` in `.env` to your server ID and restart the bot. Global commands can take up to an hour to propagate.
- **A provider shows `disabled (HTTP 401)` in `/status`** — Its API key is invalid or revoked. Update it in `.env` and restart.
- **A provider shows `cooling down`** — It hit a rate limit (`429`) or repeated `5xx` errors; UnCaps is automatically routing traffic to the next healthy provider until the cooldown ends.
