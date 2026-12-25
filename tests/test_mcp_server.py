"""End-to-end stdio integration tests for the acp-mcp MCP server."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_SCRIPT = str(ROOT / "acp_mcp.py")
MOCK_AGENT = str(ROOT / "tests" / "mock_acp_agent.py")


class McpStdioIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def _send(self, proc: asyncio.subprocess.Process, msg: dict) -> None:
        assert proc.stdin is not None
        proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await proc.stdin.drain()

    async def _recv(self, proc: asyncio.subprocess.Process, timeout: float = 10.0) -> dict:
        assert proc.stdout is not None
        line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
        self.assertTrue(line, "Unexpected EOF from acp-mcp server")
        return json.loads(line.decode("utf-8"))

    async def test_full_mcp_lifecycle_over_stdio(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"mock={sys.executable} {MOCK_AGENT}",
            "--permission-policy",
            "allow_once",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "test-host", "version": "1.0"},
                    },
                },
            )
            init_resp = await self._recv(proc)
            self.assertEqual(init_resp["result"]["protocolVersion"], "2025-03-26")
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "acp-mcp")

            await self._send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

            # ping + logging/setLevel
            await self._send(proc, {"jsonrpc": "2.0", "id": 11, "method": "ping"})
            self.assertEqual((await self._recv(proc))["result"], {})

            await self._send(
                proc,
                {"jsonrpc": "2.0", "id": 12, "method": "logging/setLevel", "params": {"level": "error"}},
            )
            self.assertEqual((await self._recv(proc))["result"], {})

            # tools/list
            await self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tools_resp = await self._recv(proc)
            tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
            self.assertTrue(
                {
                    "list_agents",
                    "run_agent",
                    "start_session",
                    "load_session",
                    "set_mode",
                    "set_config_option",
                    "set_model",
                    "list_permissions",
                    "respond_permission",
                    "prompt_session",
                    "cancel_session",
                    "list_sessions",
                    "close_session",
                    "stop_agent",
                }.issubset(tool_names)
            )

            # list_agents before start
            await self._send(
                proc,
                {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "list_agents"}},
            )
            agents_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
            self.assertEqual(agents_payload["agents"][0]["name"], "mock")
            self.assertFalse(agents_payload["agents"][0]["running"])

            with tempfile.TemporaryDirectory() as cwd:
                # One-shot run_agent
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {
                                "prompt": "first task need_permission",
                                "cwd": cwd,
                                "include_thoughts": True,
                            },
                        },
                    },
                )
                run_resp = await self._recv(proc)
                self.assertFalse(run_resp["result"]["isError"])
                payload = json.loads(run_resp["result"]["content"][0]["text"])
                sid = payload["session_id"]
                self.assertTrue(sid.startswith("mock:"))
                self.assertEqual(payload["agent"], "mock")
                self.assertEqual(payload["turns"], 1)
                self.assertIn("perm=selected:allow-once", payload["text"])
                self.assertIn("thoughts", payload)

                # Remote ACP error returns tool isError=true (NOT top-level MCP error)
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 31,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "rpc_error:x"},
                        },
                    },
                )
                rpc_err_resp = await self._recv(proc)
                self.assertIn("result", rpc_err_resp)
                self.assertTrue(rpc_err_resp["result"]["isError"])
                self.assertIn("upstream unsupported", rpc_err_resp["result"]["content"][0]["text"])

                # Follow-up prompt on same session
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "second task"},
                        },
                    },
                )
                follow_resp = await self._recv(proc)
                follow_payload = json.loads(follow_resp["result"]["content"][0]["text"])
                self.assertEqual(follow_payload["text"], "echo[3:code:default-model]: second task")

                # Switch model mid-session
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 41,
                        "method": "tools/call",
                        "params": {
                            "name": "set_model",
                            "arguments": {"session_id": sid, "model_id": "fast-model"},
                        },
                    },
                )
                model_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertEqual(model_payload["current_model_id"], "fast-model")

                # Switch mode and config option mid-session
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 42,
                        "method": "tools/call",
                        "params": {
                            "name": "set_mode",
                            "arguments": {"session_id": sid, "mode_id": "plan"},
                        },
                    },
                )
                mode_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertEqual(mode_payload["current_mode_id"], "plan")

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 43,
                        "method": "tools/call",
                        "params": {
                            "name": "set_config_option",
                            "arguments": {"session_id": sid, "config_id": "reasoning", "value": "high"},
                        },
                    },
                )
                cfg_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                reasoning_opt = next(o for o in cfg_payload["config_options"] if o["id"] == "reasoning")
                self.assertEqual(reasoning_opt["currentValue"], "high")

                # Send non-text content_blocks
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 44,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {
                                "session_id": sid,
                                "prompt": "check ",
                                "content_blocks": [
                                    {"type": "resource_link", "uri": "file:///tmp/a.py", "name": "a.py"}
                                ],
                            },
                        },
                    },
                )
                blocks_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertEqual(blocks_payload["text"], "echo[4:plan:fast-model]: check [resource_link]")

                # Resume session via load_session with mcp_servers
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 45,
                        "method": "tools/call",
                        "params": {
                            "name": "load_session",
                            "arguments": {
                                "session_id": "saved_sess_9",
                                "cwd": cwd,
                                "mcp_servers": [{"name": "docs", "command": "echo", "args": [], "env": []}],
                            },
                        },
                    },
                )
                load_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertEqual(load_payload["session_id"], "mock:saved_sess_9")
                self.assertEqual(load_payload["upstream_session_id"], "saved_sess_9")

                # list_sessions shows both
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 46, "method": "tools/call", "params": {"name": "list_sessions"}},
                )
                sess_list = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["sessions"]
                self.assertEqual(len(sess_list), 2)

                # Close session (agent stays alive because saved_sess_9 is still open)
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "close_session",
                            "arguments": {"session_id": sid, "stop_if_idle": True},
                        },
                    },
                )
                close_payload = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertFalse(close_payload["agent_stopped"])

                # Close resumed session and stop now-idle agent
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 51,
                        "method": "tools/call",
                        "params": {
                            "name": "close_session",
                            "arguments": {"session_id": "mock:saved_sess_9", "stop_if_idle": True},
                        },
                    },
                )
                close_payload2 = json.loads((await self._recv(proc))["result"]["content"][0]["text"])
                self.assertTrue(close_payload2["agent_stopped"])

            # Concurrent cancel_session while slow prompt is in flight
            with tempfile.TemporaryDirectory() as cwd:
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "start_session", "arguments": {"cwd": cwd}},
                    },
                )
                sid2 = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["session_id"]

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid2, "prompt": "slow:long-task"},
                        },
                    },
                )
                await asyncio.sleep(0.1)
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 8,
                        "method": "tools/call",
                        "params": {"name": "cancel_session", "arguments": {"session_id": sid2}},
                    },
                )

                responses = {r["id"]: r for r in (await self._recv(proc), await self._recv(proc))}
                self.assertTrue(json.loads(responses[8]["result"]["content"][0]["text"])["cancel_sent"])
                self.assertEqual(
                    json.loads(responses[7]["result"]["content"][0]["text"])["stop_reason"],
                    "cancelled",
                )

                # Explicit stop_agent
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {"name": "stop_agent", "arguments": {"agent": "mock"}},
                    },
                )
                self.assertTrue(json.loads((await self._recv(proc))["result"]["content"][0]["text"])["stopped"])

            assert proc.stdin is not None
            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=5.0), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_validation_errors_and_multi_agent_session_isolation(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"a={sys.executable} {MOCK_AGENT}",
            "--agent",
            f"b={sys.executable} {MOCK_AGENT}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            # Invalid JSON -> -32700
            assert proc.stdin is not None
            proc.stdin.write(b"{not json\n")
            await proc.stdin.drain()
            self.assertEqual((await self._recv(proc))["error"]["code"], -32700)

            # Unknown MCP method -> -32601
            await self._send(proc, {"jsonrpc": "2.0", "id": 1, "method": "nope"})
            self.assertEqual((await self._recv(proc))["error"]["code"], -32601)

            # Unknown tool -> -32602
            await self._send(
                proc,
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "does_not_exist"}},
            )
            self.assertEqual((await self._recv(proc))["error"]["code"], -32602)

            # Falsy non-object arguments: [] -> -32602
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "list_agents", "arguments": []},
                },
            )
            self.assertEqual((await self._recv(proc))["error"]["code"], -32602)

            # Unknown extra key rejected -> -32602
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "run_agent", "arguments": {"prompt": "hi", "model": "bad"}},
                },
            )
            self.assertEqual((await self._recv(proc))["error"]["code"], -32602)

            # Overflow float (1e309 -> inf) rejected -> -32602
            proc.stdin.write(
                b'{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"run_agent","arguments":{"prompt":"hi","timeout_seconds":1e309}}}\n'
            )
            await proc.stdin.drain()
            self.assertEqual((await self._recv(proc))["error"]["code"], -32602)

            # Empty prompt + empty content_blocks rejected WITHOUT starting agent
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {"name": "run_agent", "arguments": {"agent": "a", "prompt": "", "content_blocks": []}},
                },
            )
            empty_resp = await self._recv(proc)
            self.assertTrue(empty_resp["result"]["isError"])

            await self._send(
                proc,
                {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "list_agents"}},
            )
            agents = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["agents"]
            self.assertFalse(any(a["running"] for a in agents))

            # Both agents return upstream "sess_1"; bridge namespaces them separately.
            with tempfile.TemporaryDirectory() as cwd:
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 8,
                        "method": "tools/call",
                        "params": {"name": "start_session", "arguments": {"agent": "a", "cwd": cwd}},
                    },
                )
                sid_a = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["session_id"]

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {"name": "start_session", "arguments": {"agent": "b", "cwd": cwd}},
                    },
                )
                sid_b = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["session_id"]

                self.assertEqual(sid_a, "a:sess_1")
                self.assertEqual(sid_b, "b:sess_1")
                self.assertNotEqual(sid_a, sid_b)

            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=5.0), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_permission_forwarding_duplicate_and_eof_shutdown(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"mock={sys.executable} {MOCK_AGENT}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {"name": "test-host", "version": "1.0"},
                    },
                },
            )
            init_resp = await self._recv(proc)
            self.assertIn("logging", init_resp["result"]["capabilities"])

            with tempfile.TemporaryDirectory() as cwd:
                # Forwarded permission + duplicate respond_permission check
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {
                                "prompt": "please need_permission",
                                "cwd": cwd,
                                "model_id": "fast-model",
                            },
                        },
                    },
                )
                notif = await self._recv(proc)
                self.assertEqual(notif["method"], "notifications/message")
                perm_id = notif["params"]["data"]["permission_id"]

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_permissions"}},
                )
                perms = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["permissions"]
                self.assertEqual(len(perms), 1)

                # Invalid option_id rejected without resolving pending permission
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 31,
                        "method": "tools/call",
                        "params": {
                            "name": "respond_permission",
                            "arguments": {"permission_id": perm_id, "option_id": "bogus"},
                        },
                    },
                )
                self.assertTrue((await self._recv(proc))["result"]["isError"])

                # Send two back-to-back valid responses: first succeeds, second errors.
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "respond_permission",
                            "arguments": {"permission_id": perm_id, "option_id": "reject-once"},
                        },
                    },
                )
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 41,
                        "method": "tools/call",
                        "params": {
                            "name": "respond_permission",
                            "arguments": {"permission_id": perm_id, "option_id": "allow-once"},
                        },
                    },
                )
                responses = {
                    r["id"]: r
                    for r in (await self._recv(proc), await self._recv(proc), await self._recv(proc))
                }
                self.assertFalse(responses[4]["result"]["isError"])
                self.assertTrue(responses[41]["result"]["isError"])
                run_payload = json.loads(responses[2]["result"]["content"][0]["text"])
                self.assertIn("perm=selected:reject-once", run_payload["text"])

                # Park a second permission request and close stdin -> server must exit promptly (no hang).
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "run_agent", "arguments": {"prompt": "slow_with_perm:x", "cwd": cwd}},
                    },
                )
                notif2 = await self._recv(proc)
                self.assertEqual(notif2["method"], "notifications/message")

            assert proc.stdin is not None
            proc.stdin.close()
            rc = await asyncio.wait_for(proc.wait(), timeout=3.0)
            self.assertEqual(rc, 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_prompt_timeout_cancels_pending_permission(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"mock={sys.executable} {MOCK_AGENT}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            with tempfile.TemporaryDirectory() as cwd:
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {
                                "prompt": "slow_with_perm:timeout",
                                "cwd": cwd,
                                "timeout_seconds": 0.2,
                            },
                        },
                    },
                )
                notif = await self._recv(proc)
                self.assertEqual(notif["method"], "notifications/message")
                timeout_resp = await self._recv(proc, timeout=3.0)
                self.assertTrue(timeout_resp["result"]["isError"])
                self.assertIn("timed out", timeout_resp["result"]["content"][0]["text"])

                # Pending permission must be cleaned up automatically after timeout.
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_permissions"}},
                )
                perms = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["permissions"]
                self.assertEqual(perms, [])

            assert proc.stdin is not None
            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=3.0), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_regular_file_stdin_works(self) -> None:
        with tempfile.TemporaryFile() as stdin_file:
            stdin_file.write(
                b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            )
            stdin_file.seek(0)
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                BRIDGE_SCRIPT,
                "--agent",
                f"mock={sys.executable} {MOCK_AGENT}",
                stdin=stdin_file,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            resp = await self._recv(proc, timeout=5.0)
            self.assertEqual(resp["result"], {})
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=5.0), 0)

    async def _recv_response(
        self,
        proc: asyncio.subprocess.Process,
        expected_id: int,
        notifs: list[dict],
        timeout: float = 10.0,
    ) -> dict:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            self.assertGreater(remaining, 0, f"Timed out waiting for response id={expected_id}")
            msg = await self._recv(proc, timeout=remaining)
            if "method" in msg and "id" not in msg:
                notifs.append(msg)
                continue
            self.assertEqual(msg.get("id"), expected_id, f"Unexpected message: {msg!r}")
            return msg

    async def test_mcp_tasks_lifecycle_permissions_cancel_and_errors(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"mock={sys.executable} {MOCK_AGENT}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        notifs: list[dict] = []
        try:
            # 1. Capability negotiation for 2025-11-25 Tasks
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test-host", "version": "1.0"},
                    },
                },
            )
            init_resp = await self._recv_response(proc, 1, notifs)
            self.assertEqual(init_resp["result"]["protocolVersion"], "2025-11-25")
            tasks_cap = init_resp["result"]["capabilities"]["tasks"]
            self.assertIn("list", tasks_cap)
            self.assertIn("cancel", tasks_cap)
            self.assertIn("call", tasks_cap["requests"]["tools"])

            # 2. tools/list exposes execution.taskSupport
            await self._send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            tools = (await self._recv_response(proc, 2, notifs))["result"]["tools"]
            by_name = {t["name"]: t for t in tools}
            self.assertEqual(by_name["run_agent"]["execution"]["taskSupport"], "optional")
            self.assertEqual(by_name["prompt_session"]["execution"]["taskSupport"], "optional")
            self.assertEqual(by_name["list_agents"]["execution"]["taskSupport"], "forbidden")

            # 3. Validation errors for task requests (-32602)
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "list_agents", "task": {}},
                },
            )
            self.assertEqual((await self._recv_response(proc, 3, notifs))["error"]["code"], -32602)

            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {"ttl": -5}},
                },
            )
            self.assertEqual((await self._recv_response(proc, 4, notifs))["error"]["code"], -32602)

            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": "bad"},
                },
            )
            self.assertEqual((await self._recv_response(proc, 5, notifs))["error"]["code"], -32602)

            await self._send(
                proc,
                {"jsonrpc": "2.0", "id": 6, "method": "tasks/get", "params": {"taskId": "missing"}},
            )
            self.assertEqual((await self._recv_response(proc, 6, notifs))["error"]["code"], -32602)

            with tempfile.TemporaryDirectory() as cwd:
                # 4. Task-augmented run_agent completes while host stays unblocked
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {"prompt": "hello async", "cwd": cwd},
                            "task": {"ttl": 60000},
                        },
                    },
                )
                create_resp = await self._recv_response(proc, 10, notifs)
                task = create_resp["result"]["task"]
                task_id = task["taskId"]
                self.assertEqual(task["status"], "working")
                self.assertEqual(task["ttl"], 60000)
                self.assertIn("pollInterval", task)
                self.assertIn("createdAt", task)
                self.assertIn("lastUpdatedAt", task)

                # Host can call ping and tasks/list concurrently
                await self._send(proc, {"jsonrpc": "2.0", "id": 11, "method": "ping"})
                self.assertEqual((await self._recv_response(proc, 11, notifs))["result"], {})

                await self._send(proc, {"jsonrpc": "2.0", "id": 12, "method": "tasks/list"})
                listed = (await self._recv_response(proc, 12, notifs))["result"]["tasks"]
                self.assertTrue(any(t["taskId"] == task_id for t in listed))

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 13, "method": "tasks/result", "params": {"taskId": task_id}},
                )
                task_res = (await self._recv_response(proc, 13, notifs))["result"]
                self.assertFalse(task_res["isError"])
                self.assertEqual(
                    task_res["_meta"]["io.modelcontextprotocol/related-task"],
                    {"taskId": task_id},
                )
                run_payload = json.loads(task_res["content"][0]["text"])
                sid = run_payload["session_id"]
                self.assertIn("hello async", run_payload["text"])

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 14, "method": "tasks/get", "params": {"taskId": task_id}},
                )
                self.assertEqual((await self._recv_response(proc, 14, notifs))["result"]["status"], "completed")

                # Cannot cancel already-terminal task
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 15, "method": "tasks/cancel", "params": {"taskId": task_id}},
                )
                self.assertEqual((await self._recv_response(proc, 15, notifs))["error"]["code"], -32602)

                # 5. Forwarded permission transitions prompt_session task -> input_required -> working -> completed
                notifs.clear()
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 20,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "need_permission"},
                            "task": {},
                        },
                    },
                )
                perm_task_id = (await self._recv_response(proc, 20, notifs))["result"]["task"]["taskId"]

                # Wait until both input_required status notification and permission notification arrive
                deadline = asyncio.get_running_loop().time() + 5.0
                while True:
                    has_input_req = any(
                        n["method"] == "notifications/tasks/status"
                        and n["params"]["taskId"] == perm_task_id
                        and n["params"]["status"] == "input_required"
                        for n in notifs
                    )
                    perm_notif = next(
                        (
                            n
                            for n in notifs
                            if n["method"] == "notifications/message"
                            and n["params"].get("data", {}).get("task_id") == perm_task_id
                        ),
                        None,
                    )
                    if has_input_req and perm_notif is not None:
                        break
                    remaining = deadline - asyncio.get_running_loop().time()
                    self.assertGreater(remaining, 0, f"Did not receive input_required + permission: {notifs!r}")
                    notifs.append(await self._recv(proc, timeout=remaining))

                self.assertEqual(
                    perm_notif["params"]["_meta"]["io.modelcontextprotocol/related-task"],
                    {"taskId": perm_task_id},
                )
                perm_id = perm_notif["params"]["data"]["permission_id"]

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 21, "method": "tasks/get", "params": {"taskId": perm_task_id}},
                )
                self.assertEqual((await self._recv_response(proc, 21, notifs))["result"]["status"], "input_required")

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 22,
                        "method": "tools/call",
                        "params": {
                            "name": "respond_permission",
                            "arguments": {"permission_id": perm_id, "option_id": "allow-once"},
                        },
                    },
                )
                self.assertFalse((await self._recv_response(proc, 22, notifs))["result"]["isError"])

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 23, "method": "tasks/result", "params": {"taskId": perm_task_id}},
                )
                perm_res = (await self._recv_response(proc, 23, notifs))["result"]
                self.assertIn("perm=selected:allow-once", json.loads(perm_res["content"][0]["text"])["text"])

                # 6. Cancel a slow background task via tasks/cancel
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 30,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "slow:long"},
                            "task": {},
                        },
                    },
                )
                cancel_task_id = (await self._recv_response(proc, 30, notifs))["result"]["task"]["taskId"]
                await asyncio.sleep(0.1)

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 31, "method": "tasks/cancel", "params": {"taskId": cancel_task_id}},
                )
                cancel_resp = await self._recv_response(proc, 31, notifs)
                self.assertEqual(cancel_resp["result"]["status"], "cancelled")

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 32, "method": "tasks/result", "params": {"taskId": cancel_task_id}},
                )
                self.assertEqual((await self._recv_response(proc, 32, notifs))["error"]["code"], -32603)

                # 7. Failing task transitions to failed with isError=true result
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 40,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {"prompt": "", "cwd": cwd},
                            "task": {},
                        },
                    },
                )
                fail_task_id = (await self._recv_response(proc, 40, notifs))["result"]["task"]["taskId"]
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 41, "method": "tasks/result", "params": {"taskId": fail_task_id}},
                )
                fail_res = (await self._recv_response(proc, 41, notifs))["result"]
                self.assertTrue(fail_res["isError"])
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 42, "method": "tasks/get", "params": {"taskId": fail_task_id}},
                )
                self.assertEqual((await self._recv_response(proc, 42, notifs))["result"]["status"], "failed")

                # Verify EOF shutdown while a background task is parked in input_required exits cleanly
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 50,
                        "method": "tools/call",
                        "params": {
                            "name": "run_agent",
                            "arguments": {"prompt": "slow_with_perm:eof", "cwd": cwd},
                            "task": {},
                        },
                    },
                )
                eof_task_id = (await self._recv_response(proc, 50, notifs))["result"]["task"]["taskId"]
                deadline = asyncio.get_running_loop().time() + 5.0
                while not any(
                    n["method"] == "notifications/tasks/status"
                    and n["params"]["taskId"] == eof_task_id
                    and n["params"]["status"] == "input_required"
                    for n in notifs
                ):
                    remaining = deadline - asyncio.get_running_loop().time()
                    self.assertGreater(remaining, 0)
                    notifs.append(await self._recv(proc, timeout=remaining))

            assert proc.stdin is not None
            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=3.0), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_mcp_tasks_ordering_concurrency_log_filter_and_waiter_cancel(self) -> None:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            BRIDGE_SCRIPT,
            "--agent",
            f"mock={sys.executable} {MOCK_AGENT}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await self._send(
                proc,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test-host", "version": "1.0"},
                    },
                },
            )
            await self._recv(proc)

            with tempfile.TemporaryDirectory() as cwd:
                # 1. Fast-failing task MUST emit CreateTaskResult strictly BEFORE notifications/tasks/status
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "run_agent", "arguments": {"prompt": "", "cwd": cwd}, "task": {}},
                    },
                )
                first_msg = await self._recv(proc)
                self.assertEqual(first_msg.get("id"), 2, f"Expected CreateTaskResult first, got {first_msg!r}")
                fast_tid = first_msg["result"]["task"]["taskId"]
                second_msg = await self._recv(proc)
                self.assertEqual(second_msg.get("method"), "notifications/tasks/status")
                self.assertEqual(second_msg["params"]["taskId"], fast_tid)
                self.assertEqual(second_msg["params"]["status"], "failed")

                # 2. logging/setLevel=error suppresses notifications/message but NOT notifications/tasks/status
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 3, "method": "logging/setLevel", "params": {"level": "error"}},
                )
                self.assertEqual((await self._recv(proc))["result"], {})

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "start_session", "arguments": {"cwd": cwd}},
                    },
                )
                sid = json.loads((await self._recv(proc))["result"]["content"][0]["text"])["session_id"]

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "need_permission"},
                            "task": {},
                        },
                    },
                )
                task_a_resp = await self._recv(proc)
                self.assertEqual(task_a_resp.get("id"), 5)
                task_a_id = task_a_resp["result"]["task"]["taskId"]

                status_notif = await self._recv(proc)
                self.assertEqual(status_notif["method"], "notifications/tasks/status")
                self.assertEqual(status_notif["params"]["taskId"], task_a_id)
                self.assertEqual(status_notif["params"]["status"], "input_required")

                # 3. Concurrent prompt_session (both sync and task-augmented) MUST NOT clobber Task A
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "prompt_session", "arguments": {"session_id": sid, "prompt": "clash"}},
                    },
                )
                clash_sync = await self._recv(proc)
                self.assertTrue(clash_sync["result"]["isError"])

                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "prompt_session",
                            "arguments": {"session_id": sid, "prompt": "clash2"},
                            "task": {},
                        },
                    },
                )
                clash_create = await self._recv(proc)
                clash_tid = clash_create["result"]["task"]["taskId"]
                notifs: list[dict] = []
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 8, "method": "tasks/result", "params": {"taskId": clash_tid}},
                )
                clash_res = await self._recv_response(proc, 8, notifs)
                self.assertTrue(clash_res["result"]["isError"])

                # Task A's pending permission must STILL be present and correlated with task_a_id
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "list_permissions"}},
                )
                perms = json.loads((await self._recv_response(proc, 9, notifs))["result"]["content"][0]["text"])[
                    "permissions"
                ]
                self.assertEqual(len(perms), 1)
                self.assertEqual(perms[0]["task_id"], task_a_id)
                self.assertFalse(
                    any(n["method"] == "notifications/message" for n in notifs),
                    f"notifications/message should be suppressed at error level: {notifs!r}",
                )

                # 4. notifications/cancelled on a tasks/result waiter must NOT cancel Task A
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 10, "method": "tasks/result", "params": {"taskId": task_a_id}},
                )
                await asyncio.sleep(0.05)
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 10}},
                )
                await asyncio.sleep(0.05)
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 11, "method": "tasks/get", "params": {"taskId": task_a_id}},
                )
                self.assertEqual(
                    (await self._recv_response(proc, 11, notifs))["result"]["status"],
                    "input_required",
                )

                # 5. tasks/cancel while parked in input_required clears list_permissions immediately
                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 12, "method": "tasks/cancel", "params": {"taskId": task_a_id}},
                )
                self.assertEqual((await self._recv_response(proc, 12, notifs))["result"]["status"], "cancelled")

                await self._send(
                    proc,
                    {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "list_permissions"}},
                )
                perms_after = json.loads(
                    (await self._recv_response(proc, 13, notifs))["result"]["content"][0]["text"]
                )["permissions"]
                self.assertEqual(perms_after, [])

                # Immediate follow-up prompt on the same session succeeds
                await self._send(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {"name": "prompt_session", "arguments": {"session_id": sid, "prompt": "after"}},
                    },
                )
                after_resp = await self._recv_response(proc, 14, notifs)
                self.assertFalse(after_resp["result"]["isError"])
                self.assertIn("after", json.loads(after_resp["result"]["content"][0]["text"])["text"])

            assert proc.stdin is not None
            proc.stdin.close()
            self.assertEqual(await asyncio.wait_for(proc.wait(), timeout=3.0), 0)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def test_mcp_tasks_validation_and_version_negotiation(self) -> None:
        import acp_mcp

        # Older protocol version omits capabilities.tasks and Tool.execution
        old_server = acp_mcp.McpBridgeServer(acp_mcp.SessionManager(acp_mcp.load_config()))
        init_old = await old_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            }
        )
        assert init_old is not None
        self.assertNotIn("tasks", init_old["result"]["capabilities"])
        tools_old = await old_server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert tools_old is not None
        self.assertTrue(all("execution" not in t for t in tools_old["result"]["tools"]))
        old_tasks_list = await old_server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tasks/list"})
        assert old_tasks_list is not None
        self.assertEqual(old_tasks_list["error"]["code"], acp_mcp.METHOD_NOT_FOUND)
        old_task_call = await old_server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {}},
            }
        )
        assert old_task_call is not None
        self.assertEqual(old_task_call["error"]["code"], acp_mcp.INVALID_PARAMS)

        # 2025-11-25 strict parameter validation
        server = acp_mcp.McpBridgeServer(acp_mcp.SessionManager(acp_mcp.load_config()))
        await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            }
        )
        invalid_cases = [
            {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": None},
            {"name": "list_agents", "task": None},
            {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {"ttl": 0}},
            {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {"ttl": True}},
            {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {"ttl": "60"}},
            {"name": "run_agent", "arguments": {"prompt": "hi"}, "task": {"extra": 1}},
            {"name": "run_agent", "arguments": {"prompt": 123}, "task": {}},
        ]
        for idx, params in enumerate(invalid_cases, start=10):
            resp = await server.handle_message({"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": params})
            assert resp is not None
            self.assertEqual(resp["error"]["code"], acp_mcp.INVALID_PARAMS, f"case {params!r} -> {resp!r}")

        # No tasks created by rejected calls
        listed = await server.handle_message({"jsonrpc": "2.0", "id": 50, "method": "tasks/list"})
        assert listed is not None
        self.assertEqual(listed["result"]["tasks"], [])

        # Extra keys and invalid cursor values rejected with -32602
        bad_task_msgs = [
            {"jsonrpc": "2.0", "id": 60, "method": "tasks/get", "params": {"taskId": "x", "extra": 1}},
            {"jsonrpc": "2.0", "id": 61, "method": "tasks/result", "params": {"taskId": "x", "extra": 1}},
            {"jsonrpc": "2.0", "id": 62, "method": "tasks/cancel", "params": {"taskId": "x", "extra": 1}},
            {"jsonrpc": "2.0", "id": 63, "method": "tasks/list", "params": {"limit": 10}},
            {"jsonrpc": "2.0", "id": 64, "method": "tasks/list", "params": {"cursor": None}},
            {"jsonrpc": "2.0", "id": 65, "method": "tasks/list", "params": {"cursor": ""}},
            {"jsonrpc": "2.0", "id": 66, "method": "tasks/list", "params": {"cursor": "-1"}},
            {"jsonrpc": "2.0", "id": 67, "method": "tasks/list", "params": {"cursor": "²"}},
            {"jsonrpc": "2.0", "id": 68, "method": "tasks/list", "params": {"cursor": "٠"}},
            {"jsonrpc": "2.0", "id": 69, "method": "tasks/list", "params": {"cursor": "9" * 5000}},
        ]
        for msg in bad_task_msgs:
            resp = await server.handle_message(msg)
            assert resp is not None
            self.assertEqual(resp["error"]["code"], acp_mcp.INVALID_PARAMS, f"msg {msg!r} -> {resp!r}")

    async def test_task_manager_ttl_eviction_pagination_and_permission_races(self) -> None:
        import acp_mcp

        tm = acp_mcp.TaskManager()
        # TTL clamping
        self.assertEqual(tm.parse_task_params({"ttl": None}), acp_mcp.DEFAULT_TASK_TTL_MS)
        self.assertEqual(tm.parse_task_params({"ttl": acp_mcp.MAX_TASK_TTL_MS * 10}), acp_mcp.MAX_TASK_TTL_MS)
        self.assertEqual(tm.parse_task_params({"ttl": 0.5}), 1)

        # Short TTL expiry
        exp_rec = await tm.create_task("run_agent", 20, lambda: asyncio.sleep(0, result={"content": [], "isError": False}))
        await exp_rec.done_event.wait()
        await asyncio.sleep(0.04)
        with self.assertRaises(acp_mcp.JsonRpcError):
            tm.get_task(exp_rec.task_id)

        # Pagination + earliest-expiry eviction + exact MAX_STORED_TASKS bound
        long_rec = await tm.create_task("run_agent", 600_000, lambda: asyncio.sleep(0, result={"content": [], "isError": False}))
        await long_rec.done_event.wait()
        short_rec = await tm.create_task("run_agent", 5_000, lambda: asyncio.sleep(0, result={"content": [], "isError": False}))
        await short_rec.done_event.wait()
        for _ in range(acp_mcp.MAX_STORED_TASKS - 1):
            rec = await tm.create_task("run_agent", 300_000, lambda: asyncio.sleep(0, result={"content": [], "isError": False}))
            await rec.done_event.wait()
        self.assertEqual(len(tm._tasks), acp_mcp.MAX_STORED_TASKS)
        self.assertNotIn(short_rec.task_id, tm._tasks)
        self.assertIn(long_rec.task_id, tm._tasks)

        seen: list[str] = []
        cursor: str | None = None
        while True:
            page = tm.list_tasks(cursor=cursor)
            seen.extend(item["taskId"] for item in page["tasks"])
            cursor = page.get("nextCursor")
            if cursor is None:
                break
        self.assertEqual(len(seen), acp_mcp.MAX_STORED_TASKS)

        # Active task saturation cap
        tm2 = acp_mcp.TaskManager()
        gates = [asyncio.Event() for _ in range(acp_mcp.MAX_ACTIVE_TASKS)]
        for gate in gates:
            await tm2.create_task("run_agent", 60_000, lambda g=gate: g.wait())  # type: ignore[arg-type,return-value]
        with self.assertRaises(acp_mcp.JsonRpcError) as ctx:
            await tm2.create_task("run_agent", 60_000, lambda: asyncio.sleep(0, result={"content": [], "isError": False}))
        self.assertEqual(ctx.exception.code, acp_mcp.INTERNAL_ERROR)
        for gate in gates:
            gate.set()
        await tm2.close_all()

        # Stale permission_requested notification suppressed if resolved during input_required callback
        # AND spurious "working" transition suppressed on teardown CancelledError
        sm = acp_mcp.SessionManager(acp_mcp.load_config(cli_agents=[f"m={sys.executable} {MOCK_AGENT}"]))
        sm._active_task_by_session["m:s1"] = "t1"
        notified: list[dict] = []
        states: list[tuple[str, str]] = []

        async def _state_cb(tid: str, state: str, _msg: str) -> None:
            states.append((tid, state))
            if state == "input_required":
                perms = sm.list_permissions("m:s1")
                if perms:
                    sm.respond_permission(perms[0]["permission_id"], option_id="allow-once")

        async def _notify_cb(pending: dict) -> None:
            notified.append(pending)

        sm.set_task_state_callback(_state_cb)
        sm.set_permission_notifier(_notify_cb)
        outcome = await sm._handle_forwarded_permission(
            agent_name="m",
            upstream_session_id="s1",
            tool_call={"title": "Write"},
            options=[{"optionId": "allow-once", "kind": "allow_once"}],
        )
        self.assertEqual(outcome, {"outcome": "selected", "optionId": "allow-once"})
        self.assertEqual(notified, [])

        states.clear()

        async def _cancel_cb(tid: str, state: str, _msg: str) -> None:
            states.append((tid, state))

        sm.set_task_state_callback(_cancel_cb)
        perm_task = asyncio.create_task(
            sm._handle_forwarded_permission(
                agent_name="m",
                upstream_session_id="s1",
                tool_call={"title": "Cancel me"},
                options=[{"optionId": "allow-once", "kind": "allow_once"}],
            )
        )
        await asyncio.sleep(0.02)
        perm_task.cancel()
        res = await perm_task
        self.assertEqual(res, {"outcome": "cancelled"})
        self.assertEqual(states, [("t1", "input_required")])
        await sm.close_all()

    async def test_stop_agent_between_get_client_and_new_session_no_orphan(self) -> None:
        import acp_mcp

        cfg = acp_mcp.load_config(cli_agents=[f"m={sys.executable} {MOCK_AGENT}"])
        sm = acp_mcp.SessionManager(cfg)
        try:
            client = await sm.get_client("m")
            stopped = await sm.stop_agent("m")
            self.assertTrue(stopped)
            with tempfile.TemporaryDirectory() as cwd:
                with self.assertRaises(acp_mcp.AcpError):
                    await client.new_session(cwd)
            self.assertFalse(client.is_running)
            self.assertNotIn("m", sm._clients)
        finally:
            await sm.close_all()


if __name__ == "__main__":
    unittest.main()
