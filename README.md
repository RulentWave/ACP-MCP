# acp-mcp

A single-file, zero-dependency Python **MCP stdio server** ([acp_mcp.py](acp_mcp.py)) that bridges to **Agent Client Protocol (ACP)** agents (like `opencode acp`), allowing MCP-capable agents (like Antigravity/`agy`, Claude Code, etc.) to delegate tasks to ACP agents as subagents.

## Requirements

- Python 3.10+
- One or more ACP-capable agent CLIs installed (e.g., `opencode` with `opencode acp`)

## Quick Start

```bash
python3 /path/to/ACP-MCP/acp_mcp.py --agent opencode="opencode acp"
```

Or with a JSON config file (see [config.example.json](config.example.json) or set `ACP_MCP_CONFIG`):

```bash
python3 /path/to/ACP-MCP/acp_mcp.py --config config.example.json
```

### CLI Options

- `--config PATH` — JSON bridge config file (or set `ACP_MCP_CONFIG`)
- `--agent NAME=COMMAND [ARGS...]` — register an ACP agent command (repeatable)
- `--default-agent NAME` — default agent when callers omit `agent`
- `--permission-policy {allow_once,allow_always,reject,cancel,forward}` — default: `forward`
- `--timeout SECONDS` — default prompt timeout in seconds (default: `300`)

## Example MCP Configuration

```json
{
  "mcpServers": {
    "acp-subagents": {
      "command": "python3",
      "args": [
        "/path/to/ACP-MCP/acp_mcp.py",
        "--agent",
        "opencode=opencode acp"
      ]
    }
  }
}
```

## Permission Policies

Supported `--permission-policy` values for answering ACP `session/request_permission`:
- `forward` (default): queues the request, emits an MCP `notifications/message` warning (respecting `logging/setLevel`), and waits for the host to call `respond_permission` (inspectable via `list_permissions`). Pending permissions are automatically cancelled on `cancel_session`, `close_session`, `stop_agent`, prompt timeout, unexpected agent exit, or server EOF shutdown.
- `allow_once`: prefers `allow_once`, then `allow_always`, else `cancelled`
- `allow_always`: prefers `allow_always`, then `allow_once`, else `cancelled`
- `reject`: prefers `reject_once`, then `reject_always`, else `cancelled`
- `cancel`: always returns `cancelled`

## Exposed MCP Tools

- `list_agents` — list configured ACP agents, redacted `mcp_servers` summaries, and running status
- `run_agent` — one-shot prompt (text and/or `content_blocks`; auto-starts agent and session; optionally pass `agent`, `cwd`, `session_id`, `mode_id`, `model_id`, `mcp_servers`, `timeout_seconds`, `include_thoughts`)
- `start_session` — create a persistent ACP session (optionally pass `agent`, `cwd`, `mode_id`, `model_id`, `mcp_servers`)
- `load_session` — resume an existing ACP session via `session/load` (optionally pass `agent`, `cwd`, `mcp_servers`)
- `set_mode` — switch the active mode on a session (`session/set_mode`)
- `set_model` — switch the active model on a session (`session/set_model`, with `session/set_config_option` fallback)
- `set_config_option` — set an ACP session config option (`session/set_config_option`)
- `list_permissions` — list pending forwarded `session/request_permission` requests (optionally filtered by `session_id`)
- `respond_permission` — approve, reject, or cancel a pending forwarded permission request
- `prompt_session` — send a follow-up prompt (text and/or `content_blocks`; optional `timeout_seconds`, `include_thoughts`) to an active session
- `cancel_session` — send ACP `session/cancel` to abort an in-flight turn
- `list_sessions` — list active sessions managed by the bridge (optionally filtered by `agent`)
- `close_session` — remove a tracked session (optionally pass `stop_if_idle: true`)
- `stop_agent` — terminate a running ACP agent subprocess and drop its sessions

Session IDs returned by the bridge are namespaced as `<agent>:<upstream_session_id>` so multiple agents emitting identical upstream IDs (e.g., `sess_1`) never collide.

## Running Tests

```bash
python3 -W error -m unittest discover -s tests -v
```
