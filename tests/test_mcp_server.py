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
