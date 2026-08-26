# Autonomous AI Agent

An autonomous Python AI agent that accepts a natural-language instruction and
independently plans, selects tools, and executes a full workflow — generating
employee data and importing it into Microsoft Excel and Google Sheets — with
no hardcoded step sequencing.

---

## Architecture at a Glance

```
main.py  ──► agent_core.py  ──► LLMClient (Claude / GPT)
                  │                    │
           ToolRegistry          tool schemas
                  │
     ┌────────────┼──────────────────┐
     ▼            ▼                  ▼
csv_tool.py  excel_tool.py   gsheets_tool.py
                  │
          export_formats.py (.ods, .csv)

Side channels:
  history.py      → agent_history.db (SQLite run log)
  log_config.py   → JSON-structured logs to stderr
  mcp_server.py   → MCP protocol exposure (stdio)
  rich            → Live progress UI in the terminal
```

The LLM (not Python `if` statements) decides which tools to call, in what
order, with what arguments, and when to stop. Removing a tool from the
registry silently removes it from the agent's capability — no code changes
needed.

---

## Setup

### 1. Python environment

```bash
cd agent
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. API keys

**Anthropic Claude** (default backend):

```bash
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
# macOS / Linux
export ANTHROPIC_API_KEY="sk-ant-..."
```

**OpenAI GPT-4o:**

```bash
$env:OPENAI_API_KEY = "sk-..."
```

---

### 2b. Gemini backend (free, no credit card required)

The `gemini` backend uses the **Google AI Studio API** — no billing, no credit
card needed on the free tier.

**Step 1 — Get a free API key:**

1. Go to [https://aistudio.google.com](https://aistudio.google.com).
2. Click **Get API key → Create API key**.
3. Copy the key (starts with `AIza...`).

**Step 2 — Set the environment variable:**

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "AIza..."
# macOS / Linux
export GEMINI_API_KEY="AIza..."
```

**Step 3 — Run with `--model gemini`:**

```bash
python main.py --model gemini "Create a sample employee CSV and import it into Excel."
```

> **Model note:** The default is `gemini-3.6-flash` (free tier, fast, solid
> tool-calling). `gemini-3.6-pro` requires a paid billing account and is **not**
> available on the free tier — don't use it unless you have billing enabled.
> Override the model via the `GEMINI_MODEL` env var or `config.yaml`:
> ```bash
> $env:GEMINI_MODEL = "gemini-3.6-flash"
> ```

> **Free-tier rate limit:** ~15 requests per minute. The agent retries
> automatically on 429 responses (up to 4 attempts with exponential backoff).
> Auth and validation errors (4xx ≠ 429) fail immediately with a clear message.


### 3. Google Sheets OAuth Credentials (optional)

If you want the Google Sheets import to succeed, you must provide OAuth credentials so the agent can create sheets in your own Google Drive:

1. Go to [Google Cloud Console](https://console.cloud.google.com) →
   **APIs & Services → Credentials**.
2. Click **Create Credentials → OAuth client ID**.
   *(If prompted, configure the OAuth consent screen first, choosing "External" or "Internal" as appropriate, and adding yourself as a test user if External).*
3. For Application type, select **Desktop app**. Give it a name and click **Create**.
4. Download the JSON file and save it as `credentials/oauth_client.json`.
5. In the same console, enable:
   - **Google Sheets API**
   - **Google Drive API**

**First Run Consent:**
The first time you run the agent and it needs to create a Google Sheet, a browser window will automatically open. You will be prompted to sign in with your Google account and grant permission. After you consent, a `credentials/token.json` file will be created to securely cache your access, and future runs will happen silently in the background.

*(A legacy Service Account fallback is also supported; see `config.yaml` to switch `auth_method` if using a Google Workspace Shared Drive).*

---

## Running Locally

### Single instruction

```bash
python main.py "Create a sample employee CSV and import it into Excel and Google Sheets."
```

### Use GPT-4o instead of Claude

```bash
python main.py --model gpt "Create a sample employee CSV and import it into Excel."
```

### Only generate the CSV (verify single-tool routing)

```bash
python main.py "Only generate the CSV, skip Excel and Sheets."
```

### Generate and export as ODS

```bash
python main.py "Generate employee data and export it as an ODS file."
```

### View run history

```bash
python main.py --history
```

### Interactive multi-turn session

```bash
python main.py --interactive
# You> Create a sample employee CSV.
# You> Now also import it into Excel.
# You> reset
# You> exit
```

### Machine-readable progress events (for UI integration)

```bash
python main.py --json-output "Generate the CSV." | jq .
```

---

## Running in Docker

### Build and run

```bash
docker-compose up --build
```

### Override the instruction

```bash
docker-compose run agent "Only generate the CSV, skip Excel and Sheets."
```

### Custom env vars

```bash
ANTHROPIC_API_KEY=sk-ant-... AGENT_MODEL=claude docker-compose up
```

### Run the MCP server in Docker

```bash
docker-compose --profile mcp up mcp-server
```

---

## Running the MCP Server

The MCP server exposes all tools to any MCP-compatible client (e.g. Claude
Desktop, Cursor):

```bash
python mcp_server.py
```

The server communicates over **stdio** using the Model Context Protocol.

To configure Claude Desktop, add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "autonomous-agent": {
      "command": "python",
      "args": ["/absolute/path/to/agent/mcp_server.py"],
      "env": {
        "ANTHROPIC_API_KEY": "sk-ant-..."
      }
    }
  }
}
```

---

## Running Tests

```bash
cd agent
pytest tests/ -v --tb=short
```

### Test coverage by module

| Test file | What it covers |
|-----------|----------------|
| `test_csv_tool.py` | CSV generation, headers, row count, ID uniqueness, error handling |
| `test_excel_tool.py` | openpyxl backend, COM fallback, env var override, ODS/XLSX/CSV output |
| `test_gsheets_tool.py` | Fast-fail on missing creds, actionable error message, mocked Google APIs |
| `test_agent_core.py` | ToolRegistry, plan validation, AgentLoop step log, routing, history |

---

## Configuration

All settings in `config.yaml` can be overridden by environment variables:

| Env var | Config key | Default |
|---------|-----------|---------|
| `AGENT_MODEL` | `agent.model` | `claude` |
| `LOG_LEVEL` | `agent.log_level` | `INFO` |
| `AGENT_MAX_ITERATIONS` | `agent.max_iterations` | `20` |
| `EXCEL_BACKEND` | `tools.import_csv_to_excel.backend` | `openpyxl` |
| `GSHEETS_CREDENTIALS_PATH` | `tools.import_csv_to_google_sheets.credentials_path` | `credentials/service_account.json` |

---

## Design Principles

1. **No hardcoded sequencing** — The LLM drives all tool selection. The
   Python agent loop is a generic while-loop.
2. **Plan validation** — Before any tool runs, the plan is checked against
   the tool registry. Unknown tool names cause an immediate abort.
3. **SQLite-only history** — `agent_history.db` is the single source of
   truth for run data (no redundant JSONL file).
4. **Smart retry** — Only transient errors (network, 5xx) are retried.
   Config / auth errors fail immediately with an actionable message.
5. **Abstract LLM interface** — `LLMClient.plan()` / `.call_with_tools()` /
   `.build_tool_result_message()` — zero branching in the agent loop.

---

## File Structure

```
agent/
├── main.py                 CLI entry point
├── agent_core.py           ToolRegistry + AgentLoop
├── llm_client.py           LLMClient interface (Claude + GPT)
├── history.py              SQLite run history
├── log_config.py           JSON structured logging
├── mcp_server.py           MCP server (stdio)
├── config.yaml             Default configuration
├── requirements.txt        Python dependencies
├── Dockerfile
├── docker-compose.yml
├── README.md
├── tools/
│   ├── __init__.py
│   ├── csv_tool.py         generate_employee_csv
│   ├── excel_tool.py       import_csv_to_excel (openpyxl + COM)
│   ├── gsheets_tool.py     import_csv_to_google_sheets
│   ├── export_formats.py   export_data (csv / xlsx / ods)
│   └── retry_utils.py      Tenacity retry decorator
└── tests/
    ├── __init__.py
    ├── test_csv_tool.py
    ├── test_excel_tool.py
    ├── test_gsheets_tool.py
    └── test_agent_core.py
```
