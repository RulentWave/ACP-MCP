#!/usr/bin/env python3
"""Minimal realistic ACP v1 stdio agent for testing acp-mcp."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any


def send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
    sys.stdout.flush()


class MockAcpAgent:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 100
        self._pending_perm: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._cancelled: set[str] = set()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_counter = 0

    def _safe_send(self, msg: dict[str, Any]) -> None:
        with self._lock:
            send(msg)

    def _safe_send_raw(self, data: bytes) -> None:
        with self._lock:
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    def _request_permission(self, session_id: str, title: str) -> dict[str, Any]:
        ev = threading.Event()
        holder: dict[str, Any] = {}
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._pending_perm[req_id] = (ev, holder)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "session/request_permission",
                    "params": {
                        "sessionId": session_id,
                        "toolCall": {"toolCallId": "tc_perm_1", "title": title},
                        "options": [
                            {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
                            {"optionId": "allow-always", "name": "Allow always", "kind": "allow_always"},
                            {"optionId": "reject-once", "name": "Reject", "kind": "reject_once"},
                        ],
                    },
                }
            )
        ev.wait(timeout=5.0)
        with self._lock:
            self._pending_perm.pop(req_id, None)
        return holder

    def _handle_prompt(self, req_id: int, params: dict[str, Any]) -> None:
        session_id = params["sessionId"]
        blocks = params.get("prompt", [])
        text = "".join(
            b.get("text", "") if b.get("type") == "text" else f"[{b.get('type', 'block')}]"
            for b in blocks
            if isinstance(b, dict)
        )
        with self._lock:
            sess = self._sessions.setdefault(
                session_id,
                {"turns": 0, "mode": "code", "model": "default-model"},
            )
            sess["turns"] += 1
            turn_num = sess["turns"]
            mode = sess["mode"]
            model = sess["model"]
            self._cancelled.discard(session_id)

        if text.startswith("rpc_error:"):
            self._safe_send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": "upstream unsupported"},
                }
            )
            return

        if text.startswith("bad_error_code:"):
            self._safe_send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": "NOT_AN_INT", "message": "weird error"},
                }
            )
            return

        if text.startswith("bool_id_spoof:"):
            # Send a bogus response with id=true (equals req_id=1 in Python) before real reply.
            self._safe_send({"jsonrpc": "2.0", "id": True, "result": {"stopReason": "spoofed"}})

        if text.startswith("bad_utf8:"):
            self._safe_send_raw(b"\xff\xfeinvalid\n")

        if text.startswith("crash_after_perm:"):
            with self._lock:
                perm_id = self._next_id
                self._next_id += 1
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": perm_id,
                        "method": "session/request_permission",
                        "params": {
                            "sessionId": session_id,
                            "toolCall": {"toolCallId": "tc_crash", "title": "Crash soon"},
                            "options": [
                                {"optionId": "allow-once", "name": "Allow once", "kind": "allow_once"},
                            ],
                        },
                    }
                )
            time.sleep(0.05)
            os._exit(42)

        if text.startswith("slow_with_perm:"):
            perm_result = self._request_permission(session_id, "Slow permission")
            outcome = perm_result.get("outcome", {})
            self._safe_send(
                {
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": session_id,
                        "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {
                                "type": "text",
                                "text": f"after_perm:{outcome.get('outcome')}:{outcome.get('optionId', '')}",
                            },
                        },
                    },
                }
            )
            self._safe_send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            return

        if text.startswith("slow:"):
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with self._lock:
                    cancelled = session_id in self._cancelled
                if cancelled:
                    self._safe_send(
                        {
                            "jsonrpc": "2.0",
                            "method": "session/update",
                            "params": {
                                "sessionId": session_id,
                                "update": {
                                    "sessionUpdate": "agent_message_chunk",
                                    "content": {"type": "text", "text": "cancelled"},
                                },
                            },
                        }
                    )
                    self._safe_send(
                        {"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}}
                    )
                    return
                time.sleep(0.02)
            self._safe_send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            return

        self._safe_send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": f"thinking about: {text}"},
                    },
                },
            }
        )
        self._safe_send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc_1",
                        "title": "Read README",
                        "kind": "read",
                        "status": "pending",
                    },
                },
            }
        )
        self._safe_send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "tc_1",
                        "status": "completed",
                    },
                },
            }
        )
        self._safe_send(
            {
                "jsonrpc": "2.0",
                "method": "session/update",
                "params": {
                    "sessionId": session_id,
                    "update": {
                        "sessionUpdate": "plan",
                        "entries": [{"content": "Respond to prompt", "status": "completed"}],
                    },
                },
            }
        )

        suffix = ""
        if "need_permission" in text:
            perm_result = self._request_permission(session_id, "Write output file")
            outcome = perm_result.get("outcome", {})
            suffix = f" | perm={outcome.get('outcome')}:{outcome.get('optionId', '')}"

        reply = f"echo[{turn_num}:{mode}:{model}]: {text}{suffix}"
        for chunk in (reply[:10], reply[10:]):
            if chunk:
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": {"type": "text", "text": chunk},
                            },
                        },
                    }
                )

        self._safe_send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})

    def run(self) -> None:
        no_set_model = "--no-set-model" in sys.argv
        fail_set_model = "--fail-set-model" in sys.argv
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            has_id = "id" in msg
            method = msg.get("method")

            # Response to our server-to-client request (e.g., request_permission).
            if has_id and method is None:
                req_id = msg["id"]
                with self._lock:
                    entry = self._pending_perm.get(req_id)
                if entry is not None:
                    ev, holder = entry
                    holder.update(msg.get("result") or {})
                    ev.set()
                continue

            if method == "initialize":
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "protocolVersion": 1,
                            "agentCapabilities": {"loadSession": True},
                            "agentInfo": {"name": "mock-acp", "version": "1.0.0"},
                            "authMethods": [],
                        },
                    }
                )
            elif method == "session/new":
                with self._lock:
                    self._session_counter += 1
                    sid = f"sess_{self._session_counter}"
                    mcp_servers = msg["params"].get("mcpServers", [])
                    self._sessions[sid] = {
                        "turns": 0,
                        "mode": "code",
                        "model": "default-model",
                        "cwd": msg["params"]["cwd"],
                        "mcpServers": mcp_servers,
                    }
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "sessionId": sid,
                            "modes": {
                                "currentModeId": "code",
                                "availableModes": [
                                    {"id": "code", "name": "Code"},
                                    {"id": "plan", "name": "Plan"},
                                ],
                            },
                            "models": {
                                "currentModelId": "default-model",
                                "availableModels": [
                                    {"modelId": "default-model", "name": "Default"},
                                    {"modelId": "fast-model", "name": "Fast"},
                                ],
                            },
                            "configOptions": [
                                {
                                    "id": "model",
                                    "category": "model",
                                    "name": "Model",
                                    "currentValue": "default-model",
                                },
                                {
                                    "id": "reasoning",
                                    "category": "reasoning",
                                    "name": "Reasoning",
                                    "currentValue": "medium",
                                },
                            ],
                        },
                    }
                )
            elif method == "session/load":
                sid = msg["params"]["sessionId"]
                mcp_servers = msg["params"].get("mcpServers", [])
                with self._lock:
                    sess = self._sessions.setdefault(
                        sid,
                        {
                            "turns": 0,
                            "mode": "code",
                            "model": "default-model",
                            "cwd": msg["params"]["cwd"],
                        },
                    )
                    sess["mcpServers"] = mcp_servers
                    mode = sess["mode"]
                    model = sess["model"]
                    reasoning = sess.get("reasoning", "medium")
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "modes": {
                                "currentModeId": mode,
                                "availableModes": [
                                    {"id": "code", "name": "Code"},
                                    {"id": "plan", "name": "Plan"},
                                ],
                            },
                            "models": {
                                "currentModelId": model,
                                "availableModels": [
                                    {"modelId": "default-model", "name": "Default"},
                                    {"modelId": "fast-model", "name": "Fast"},
                                ],
                            },
                            "configOptions": [
                                {"id": "model", "category": "model", "name": "Model", "currentValue": model},
                                {
                                    "id": "reasoning",
                                    "category": "reasoning",
                                    "name": "Reasoning",
                                    "currentValue": reasoning,
                                },
                            ],
                        },
                    }
                )
            elif method == "session/set_mode":
                sid = msg["params"]["sessionId"]
                mode_id = msg["params"]["modeId"]
                with self._lock:
                    if sid in self._sessions:
                        self._sessions[sid]["mode"] = mode_id
                self._safe_send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
            elif method == "session/set_model":
                if no_set_model:
                    self._safe_send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                elif fail_set_model:
                    self._safe_send(
                        {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32000, "message": "model unavailable"},
                        }
                    )
                else:
                    sid = msg["params"]["sessionId"]
                    model_id = msg["params"]["modelId"]
                    with self._lock:
                        if sid in self._sessions:
                            self._sessions[sid]["model"] = model_id
                    self._safe_send({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
            elif method == "session/set_config_option":
                sid = msg["params"]["sessionId"]
                cid = msg["params"].get("configId")
                val = msg["params"].get("value")
                with self._lock:
                    sess = self._sessions.get(sid, {})
                    if sid in self._sessions and cid:
                        if cid == "model":
                            sess["model"] = val
                        else:
                            sess[cid] = val
                    cur_model = sess.get("model", "default-model")
                    cur_reasoning = sess.get("reasoning", "medium")
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": {
                            "configOptions": [
                                {"id": "model", "category": "model", "name": "Model", "currentValue": cur_model},
                                {
                                    "id": "reasoning",
                                    "category": "reasoning",
                                    "name": "Reasoning",
                                    "currentValue": cur_reasoning,
                                },
                            ]
                        },
                    }
                )
            elif method == "session/cancel":
                with self._lock:
                    self._cancelled.add(msg["params"]["sessionId"])
            elif method == "session/prompt":
                t = threading.Thread(
                    target=self._handle_prompt,
                    args=(msg["id"], msg["params"]),
                    daemon=True,
                )
                t.start()
            elif has_id:
                self._safe_send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )


if __name__ == "__main__":
    MockAcpAgent().run()
