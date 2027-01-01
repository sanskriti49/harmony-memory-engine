# Harmony Memory Engine

**[Try the live demo](https://harmony-memory.onrender.com/)**, no sign-up needed. It sleeps when nobody is using it, so the first visit can take about a minute.

Harmony is a personal assistant that remembers. It learns lasting facts and preferences as you chat, brings back only the ones that matter to the message in front of it, and lets you see, change or erase everything it knows.

![Harmony's home page: the name drawn in twin lines, with a colourful ring as its letter o](docs/images/home.png)

It runs on your own computer with no account or API key. Paste an API key (Gemini, Groq, OpenRouter, OpenAI, Anthropic and more), or connect Ollama or any OpenAI-style server, when you want open-ended writing.

## Run it

You need Python 3.12 or newer. The first start downloads a small language model for search (about 90 MB).

macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m app
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app
```

Harmony opens at `http://127.0.0.1:8000`. Use `--port 8080` for another port and `--no-browser` to stop it opening a window.

Try this:

1. Say *"I'm training for a half marathon in March. I prefer kilometres for running distances."* You see what was learned, with an **Undo**.
2. Start a **New chat** and ask *"How far is a 10 mile run?"* The saved preference decides the answer: 16.09 km.
3. Say *"Remind me to book a massage next Friday"*, then *"Plan my day"*.
4. Open **Memory** and type a message into the search box to preview which memories it would bring to mind.
5. Say *"Forget the running stuff"* and choose what goes.
6. Press **Ctrl K** (or **⌘ K**) to search everything or run any command.

## What you can do

| | |
|---|---|
| **Chat** | Replies appear as they are written, and **Stop** keeps what is there so far. The ring lights up the memories behind each reply. Its colour key shows what is known of each kind, and a card asks for one thing still missing. **Private chat** neither reads nor saves memories, and **Make off the record** forgets what a chat taught it. |
| **Memory** | Every memory as a point on the ring, joined to the ones it relates to. Edit, restore an earlier version, add by hand, or export a "passport": a backup file plus a summary to paste into any other assistant. **Delete all** clears every memory and keeps your tasks and settings. |
| **Languages** | Chat in any language your model knows. "Remember", "forget", "don't save this" and the privacy rules work in English, Hindi, Hinglish and Spanish. Memories are saved in English. |
| **Tasks** | To-dos with dates written in plain words, including ones that repeat ("water the plants every Monday", "pay rent every 2 weeks") or have a time ("tomorrow at 5pm", "in 2 hours"), beside the dated memories coming up. |
| **Reminders** | A card with **Done** and **In 10 minutes** when something is due, and a notification on any device where you turn them on, even with the page closed. Tasks without a time are mentioned at 9:00 on the day, or whenever you choose. |
| **Tune-up** | A review agent finds memories that clash, repeat, or have gone stale, and proposes fixes. Nothing changes until you approve it. |
| **Home page** | Scroll to see how it works. The ring in the logo grows and shows each step. Click the logo to come back to it. |
| **Sidebar** | Pin, rename, delete and search chats, and tick off what is due next. Drag its edge to resize it, or press **Ctrl B** to shrink it to icons. The button beside the logo switches between light and dark. |
| **Any model** | Paste an API key and Harmony works out whose it is, picks a model and connects. Switch between every model the key can use and see how fast each one answers. |

![The Memory screen previewing which memories a question about coffee would recall](docs/images/memory.png)

## Put a demo online

The Docker image starts as a public demo that is safe to share. Each visitor gets a separate, empty workspace and is asked what to be called. They can add sample data to look around with, and clear it again in one click. Nobody can see anyone else's, and it is all erased after a day without a visit or when the server restarts, unless you add [accounts](#accounts). It needs no password or paid plan.

**Render (free):** sign in at [render.com](https://render.com) with GitHub, choose **New > Blueprint**, pick this repository, paste a free [Gemini API key](https://aistudio.google.com/apikey) when asked for `GEMINI_API_KEY`, and select **Apply**. `render.yaml` holds the other settings. The key gives visitors open-ended replies. Without one, or whenever its free quota runs out, the demo answers with the built-in engine instead. The free plan sleeps after 15 minutes without a visitor, and the next visit wakes it.

**Any other Docker host** needs 512 MB of memory and must run a single instance:

```bash
docker build -t harmony .
docker run -p 8000:8000 harmony
```

Demo limits (messages a minute per visitor, visitors at once) are at the top of `app/api/demo.py`, and `DEMO_CHATS_PER_DAY` caps the total. With a key, visitors' messages are sent to that provider, and the welcome screen says so.

Visitors can also paste their own API key to try other models. It answers only that visitor, does not count towards the daily cap, and is held in the server's memory without being written to disk or logs. The page keeps a copy in the visitor's browser, so it reconnects after the server sleeps.

### Reminders while the server sleeps

Harmony has to be running to send a notification. A free Render service sleeps after 15 minutes without a visitor, and a reminder that falls due then arrives when someone next opens the site, if that is within a day. For reminders on time, either use a plan that doesn't sleep, or have a free uptime checker open `https://YOUR-SITE/health` every 10 minutes. That page doesn't touch the database, so the database can still sleep.

### Accounts

With somewhere lasting to keep data, people can sign up with a username and password. They can still try Harmony as a guest first, and signing up keeps everything they have done so far. Their memories, tasks, settings and profiles then follow them to any device, and so do their chats if they turn on **Save my chats** in Settings. Guests are erased after a day away, but not by a restart.

**Free, on Render:** its free plan wipes files whenever the server sleeps, so keep the data in a free Postgres database instead. [Neon](https://neon.com/pricing) works well: it needs no card, and wakes by itself.

1. Sign up at [neon.com](https://neon.com) and create a project. Choose the region nearest your Render service. Render uses Oregon unless you changed it, which is **AWS US West 2 (Oregon)** on Neon. Every message makes dozens of small queries, so a distant region makes replies slow.
2. Select **Connect** and copy the connection string. It starts with `postgresql://`. Treat it like a password.
3. In Render, open the service, then **Environment**, add `DATABASE_URL` with that string, and save. Harmony creates its tables and turns accounts on by itself.

Neon's free plan holds 1 GB and allows 5 GB of downloads a month. Neon keeps up to 6 hours of history so a database can be restored, so something erased in Harmony can still be recovered there by the database's owner for that long.

**On your own server:** set `ACCOUNTS=true` and either use any Postgres address or keep `/srv/harmony/data` on a real disk. Serve the site over HTTPS:

```bash
docker run -p 8000:8000 -e ACCOUNTS=true -v harmony-accounts:/srv/harmony/data harmony
```

Passwords are stored as salted scrypt hashes. Ten wrong tries lock a username for 15 minutes, and changing a password signs out every other device. There is no reset by email. Whoever runs the server can set a new password with `python -m app --reset-password USERNAME`.

### Just for you

With data that is kept, and reachable only from this computer:

```bash
docker compose up -d
```

## Make it yours

Everything in **Settings** is saved per profile:

- **Assistant:** its name, tone, reply length and standing instructions. Tone, length and instructions need a connected language model.
- **Abilities:** switch any of the agent's tools off.
- **Learning:** save automatically, ask first, or only when told to, and choose which kinds of memory it may pick up.
- **Reminders:** notifications on this device, and when to mention tasks that have no time. On an iPhone or iPad, add Harmony to the Home Screen first. Notifications need HTTPS or this computer's own address (`127.0.0.1`).
- **Shortcuts:** save prompts you use often, with `{blanks}` to fill in. Type `/` in a chat to use one.
- **Appearance and Sidebar:** theme, accent colour, text size and spacing, which pages show, in what order, and which one opens first.

## Connect a language model

Open **Settings > Language model** and paste an API key. Harmony recognises the provider from the key, lists its chat models, tests a quick, low-cost one and connects. It asks whose key it is when the format doesn't say (Mistral, DeepSeek), and never tries a key on more than one provider. Pick any other model from the list to test it and switch.

Supported: Google Gemini, Groq, OpenRouter, OpenAI, Anthropic, Mistral, DeepSeek, xAI and Cerebras. When you run Harmony yourself, you can also use Ollama or any OpenAI-style server.

The browser forgets the key when you close the tab, unless you turn on **Remember on this device**. To set one for the server instead, copy `.env.example` to `.env` and set `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` and `LLM_ALLOW_INFERENCE=true`.

With a provider connected, your messages and the relevant memories are sent to it. The built-in engine sends nothing anywhere, but it works from patterns: it learns, recalls, plans, converts and calculates, and says so when a question needs a real model.

## Heading font

Headings use Tomato Grotesk when it is available and Archivo otherwise. Tomato Grotesk is a commercial font, so it is not included here. Either install its Bold style on your computer, or save your licensed bold web font as `web/assets/fonts/tomato-grotesk.woff2` (git ignores that file) and reload.

## How the agent works

- **One LangGraph turn:** interpret the message, recall memories, answer, then learn from it in the background.
- **Tool loop:** the assistant can search memory, build a briefing, manage tasks, calculate, convert units and look up dates, for up to four rounds. Tools are limited to one user, and write tools are not offered when saving is off. Models without tool support still answer.
- **Curator:** a second LangGraph agent (`app/agent/curator.py`) detects clashes and repeats from embeddings. A connected model checks each pair, and its merged wording is used only if it adds no new words.

## How memory works

- **Retrieve:** Active, unexpired, same-user records are scored with vectorized local embeddings (`content` + `applies_when` scope + slot overlap), without fixed domain taxonomies. Explicit current-turn instructions override remembered defaults.
- **Learn and update:** Fresh user-authored text grounds each atomic proposal. `_verify_mutation_target` and EOL status repair reject mismatched aliases and preserve unrelated siblings. External adjudication runs outside `user_lock` under SQLite optimistic concurrency (`revision`).
- **Forget and privacy:** Sensitive categories (health, finances, religion, children, credentials) are blocked across values and nested metadata. Sticky `guest:true` threads and `/memory-opt-out` block persistence, and deletion retires short-term context plus pending SQLite extraction jobs to prevent resurrection. The rules cover English, Hindi, Hinglish and Spanish, and can miss unusual wording or other languages.

## REST API

Interactive documentation is at `/docs` while the server runs. The web app uses the same endpoints.

- `POST /threads` — create a user-scoped thread
- `POST /chat` — send a message (`user_id`, optional `thread_id`, `guest:true`) and receive reply, status, and `trace_id`
- `POST /chat/stream` — the same turn as server-sent events: `started`, `step`, `recalled`, `tool`, `text` (a piece of the reply as it is written), `restart` (discard the pieces so far), `reply` (the whole of it), `learned`, `done`. Send `turn_id` to be able to stop it, and `replaces` to try again after a failed reply
- `POST /chat/stop` — stop the reply with that `turn_id`
- `GET /users/{user_id}/threads?q=`, `GET /threads/{id}/messages` — list or search conversations that still have their text; `limit` is 50 unless given
- `PATCH` and `DELETE /threads/{id}` — rename, pin or delete a conversation
- `GET`, `PATCH`, `DELETE /users/{user_id}/preferences` — see, change or reset settings
- `POST /users/{user_id}/reviews/{review_id}` — keep or discard something Harmony asked to remember
- `GET`, `POST`, `DELETE /session`, `POST /session/sign-up` — who is signed in, sign in, sign out and create an account (with `ACCOUNTS=true`)
- `POST /session/password`, `POST /session/close` — change the password, or delete the account and everything in it
- `PUT /users/{user_id}/name` — what to call someone, saved as a memory
- `POST` and `DELETE /users/{user_id}/samples` — add or clear the demo's sample data
- `POST /users/{user_id}/memories`, `PATCH …/{memory_id}`, `GET …/{memory_id}/history` — add, edit (with `expected_revision`) and see earlier versions
- `GET /users/{user_id}/memory-map`, `GET /users/{user_id}/recall?q=` — related memories, and a preview of what a message would recall and why
- `GET` and `POST /users/{user_id}/passport` — export and import
- `POST /users/{user_id}/tune-up`, `…/apply`, `…/{suggestion_id}/dismiss` — review memories and apply approved fixes
- `GET`, `POST`, `PATCH`, `DELETE /users/{user_id}/tasks` — tasks. Add `?zone=Europe/Lisbon` to the list to see when each reminder is due
- `POST /users/{user_id}/tasks/{task_id}/reminded` — close a reminder, or hear it again with `again_in_min`
- `GET`, `PUT`, `DELETE /users/{user_id}/devices`, `POST …/devices/test` — browsers that get notifications (Web Push)
- `GET` and `POST /settings/model`, `POST /settings/model/options` — see, change and list language models
- `POST` and `DELETE /settings/model/key` — connect a model from an API key alone, or stop using it
- `GET /threads/{id}/clarification` — fetch active disambiguation options (`1..n`, `all`, `none`)
- `POST /threads/{id}/memory-opt-out` — disable saving and delete conversation-provenance memories
- `GET /users/{user_id}/memories` — list active user memories (`key`, `value`, `kind`, `revision`, `expires_at`, `applies_when`)
- `DELETE /users/{user_id}/memories/{memory_id}` — delete one memory and retire matching short-term/queued state; add `?keep_chats=true` (what Undo does) to leave chat text readable
- `DELETE /users/{user_id}/memories` — erase all memories, tasks, settings and checkpoints for a user; add `?everything=false` to keep tasks and settings
- `GET /users/{user_id}/traces/{trace_id}` — inspect retrieval scores, revisions, rejections, and job status
- `GET /users/{user_id}/jobs` — inspect SQLite extraction job status (`pending`, `running`, `done`, `failed`, `cancelled`)
- `GET /config` and `POST /admin/flush` — inspect active provider config and wait for local queued extraction

## Validation and limits

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m evaluation.run_eval --part latency
```

To run the tests on Postgres as well, set `TEST_DATABASE_URL` to the address of an empty test database.

On Windows, use `.\.venv\Scripts\python.exe`. Set `HF_HUB_OFFLINE=1` to use the already downloaded search model without a network.

- **Offline tests:** **658 passed** (`pytest -q`), covering the engine, agent, API and privacy rules. GitHub runs them on SQLite and Postgres for every push. No model provider is called, and the search model must have been downloaded once.
- **Notifications** pass through the service run by the browser's maker (Google, Mozilla, Apple or Microsoft). Each one is encrypted so that only the browser can read it, but the service can see when one is sent. Times follow the time zone of the device used last.
- **No sign-in:** profiles only separate data; they are not password protected. Harmony listens on this computer only, refuses requests made by other websites, and needs real authentication before it is shared, except as the public demo above. To reach it by a domain name, set `ALLOWED_HOSTS`.
- **Chat text** is kept in process memory and clears on restart, along with chat names, pins and anything waiting for approval. **Save my chats** (off by default, and not offered to guests) writes chats to the database as plain text, like memories. Private chats are never written, nor are messages recognised as being about health, money, religion, children or credentials, or the replies to them. That recognition is a best effort. Forgetting a memory erases the chats it was learned in and saved messages that mention it. Other saved chats stay readable, but the model no longer reads anything said before then. Turning the setting off erases every saved chat. Memories, tasks and settings are stored in `data/`, or in Postgres when `DATABASE_URL` is a Postgres address.
- **Local latency (`all-MiniLM-L6-v2`, scripted reply, worker stopped on reply path):**
  - Clean Dec 15 run (`a5ff73a`, `tracked changes: False`, `93.7 s` cold MiniLM load): warm retrieval p95 = **31.1 / 69.3 / 144.2 ms**; warm chat overhead p95 = **377.1 / 423.8 / 288.0 ms** at 10, 50, and 200 memories (`n=10` and `n=50` saw warm-up spikes over 300 ms; `n=200` stayed within 300 ms). [Dec 15 benchmark](evaluation/reports/eval_latency_20261215T094526.md)
  - Earlier baselines measured **164.7 / 183.2 / 270.0 ms p95** on `7eaae0c` ([Dec 9 benchmark](evaluation/reports/eval_latency_20261209T140002.md)) and **381.7 / 207.7 / 274.2 ms p95** on [Dec 11](evaluation/reports/eval_latency_20261211T135202.md).
- **Live Gemini baseline & limits:** Last live Pass 2 evaluation (`183ec53`) completed 8/9 scenarios before an HTTP 503 (`4/11` expected retrieval hits, `1` false positive, `6/6` negative exclusions, `0` leaks). Current post-audit fixes are verified offline; uncached list-price scaling under `$0.02/user/month` remains unverified. Privacy rules are English-centric, and local API routes trust caller-supplied `user_id` until wrapped by production auth.

See [evaluation ledger](evaluation/reports/README.md), [architecture](docs/architecture.md), and [handoff](docs/handoff.md) for details and session archives under `sessions/`.

The earlier Streamlit demo still works with `python -m streamlit run ui/streamlit_app.py`, and `python -m scripts.demo` runs a scripted flow in the terminal.
