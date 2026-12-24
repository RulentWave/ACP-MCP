"""Unit and integration tests for AcpClient using mock_acp_agent.py."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from acp_mcp import (
    AcpClient,
    AcpError,
    AcpRpcError,
    AgentConfig,
    METHOD_NOT_FOUND,
    PermissionPolicy,
    select_permission_outcome,
)

MOCK_AGENT = str(Path(__file__).resolve().parent / "mock_acp_agent.py")


class PermissionSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.options = [
            {"optionId": "ao", "kind": "allow_once"},
            {"optionId": "aa", "kind": "allow_always"},
            {"optionId": "ro", "kind": "reject_once"},
            {"optionId": "ra", "kind": "reject_always"},
        ]

    def test_policies_matrix(self) -> None:
        cases = [
            (self.options, PermissionPolicy.ALLOW_ONCE, {"outcome": "selected", "optionId": "ao"}),
            (self.options, PermissionPolicy.ALLOW_ALWAYS, {"outcome": "selected", "optionId": "aa"}),
            (self.options, PermissionPolicy.REJECT, {"outcome": "selected", "optionId": "ro"}),
            (self.options, PermissionPolicy.CANCEL, {"outcome": "cancelled"}),
            (self.options, PermissionPolicy.FORWARD, {"outcome": "cancelled"}),
            ([], PermissionPolicy.ALLOW_ONCE, {"outcome": "cancelled"}),
            (
                [{"optionId": "aa", "kind": "allow_always"}],
                PermissionPolicy.ALLOW_ONCE,
                {"outcome": "selected", "optionId": "aa"},
            ),
            (
                [{"optionId": "ra", "kind": "reject_always"}],
                PermissionPolicy.REJECT,
                {"outcome": "selected", "optionId": "ra"},
            ),
        ]
        for options, policy, expected in cases:
            with self.subTest(policy=policy, n_options=len(options)):
                self.assertEqual(select_permission_outcome(options, policy), expected)


class AcpClientIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def _make_client(
        self,
        policy: PermissionPolicy = PermissionPolicy.ALLOW_ONCE,
        extra_args: tuple[str, ...] = (),
        **kwargs: object,
    ) -> AcpClient:
        cfg = AgentConfig(name="mock", command=sys.executable, args=(MOCK_AGENT, *extra_args))
        return AcpClient(cfg, permission_policy=policy, **kwargs)  # type: ignore[arg-type]

    def test_default_policy_is_forward(self) -> None:
        cfg = AgentConfig(name="mock", command=sys.executable, args=(MOCK_AGENT,))
        self.assertEqual(AcpClient(cfg).permission_policy, PermissionPolicy.FORWARD)

    async def test_prompt_streams_updates_and_permission_allow(self) -> None:
        client = self._make_client(PermissionPolicy.ALLOW_ONCE)
        try:
            info = await client.start()
            self.assertEqual(info["name"], "mock-acp")
            with tempfile.TemporaryDirectory() as cwd:
                created = await client.new_session(cwd)
                sid = created["sessionId"]
                await client.set_mode(sid, "plan")
                await client.set_model(sid, "fast-model")
                result = await client.prompt(sid, "hello need_permission")

            self.assertEqual(result.stop_reason, "end_turn")
            self.assertEqual(
                result.text,
                "echo[1:plan:fast-model]: hello need_permission | perm=selected:allow-once",
            )
            self.assertIn("thinking about: hello need_permission", result.thoughts)
            self.assertEqual(len(result.tool_calls), 1)
            self.assertEqual(result.tool_calls[0]["status"], "completed")
            self.assertEqual(len(result.plan), 1)
            self.assertEqual(len(result.permission_events), 1)
        finally:
            await client.close()

    async def test_permission_reject_policy(self) -> None:
        client = self._make_client(PermissionPolicy.REJECT)
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await client.new_session(cwd)
                result = await client.prompt(created["sessionId"], "need_permission")
            self.assertIn("perm=selected:reject-once", result.text)
        finally:
            await client.close()

    async def test_set_model_fallback_and_non_method_not_found_error(self) -> None:
        fallback_client = self._make_client(extra_args=("--no-set-model",))
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await fallback_client.new_session(cwd)
                sid = created["sessionId"]
                res = await fallback_client.set_model(
                    sid, "fast-model", config_options=created["configOptions"]
                )
                self.assertIn("configOptions", res)
                turn = await fallback_client.prompt(sid, "hi")
                self.assertIn(":fast-model]", turn.text)
        finally:
            await fallback_client.close()

        err_client = self._make_client(extra_args=("--fail-set-model",))
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await err_client.new_session(cwd)
                with self.assertRaises(AcpRpcError) as ctx:
                    await err_client.set_model(created["sessionId"], "fast-model")
                self.assertEqual(ctx.exception.code, -32000)
        finally:
            await err_client.close()

    async def test_remote_rpc_error_and_malformed_code_and_utf8_and_bool_id(self) -> None:
        client = self._make_client()
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await client.new_session(cwd)
                sid = created["sessionId"]

                with self.assertRaises(AcpRpcError) as ctx:
                    await client.prompt(sid, "rpc_error:x")
                self.assertEqual(ctx.exception.code, METHOD_NOT_FOUND)

                with self.assertRaises(AcpRpcError) as ctx2:
                    await client.prompt(sid, "bad_error_code:x")
                self.assertEqual(ctx2.exception.code, -32603)

                # Invalid UTF-8 line on stdout must not kill the read loop.
                res_utf8 = await client.prompt(sid, "bad_utf8:ok")
                self.assertIn("bad_utf8:ok", res_utf8.text)

                # Spoofed boolean id=true must not resolve pending integer request id.
                res_bool = await client.prompt(sid, "bool_id_spoof:real")
                self.assertEqual(res_bool.stop_reason, "end_turn")
        finally:
            await client.close()

    async def test_cancel_in_flight_prompt(self) -> None:
        client = self._make_client()
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await client.new_session(cwd)
                sid = created["sessionId"]
                task = asyncio.create_task(client.prompt(sid, "slow:work", timeout=10.0))
                await asyncio.sleep(0.1)
                await client.cancel(sid)
                result = await task
            self.assertEqual(result.stop_reason, "cancelled")
            self.assertEqual(result.text, "cancelled")
        finally:
            await client.close()

    async def test_crash_mid_permission_invokes_disconnect_and_isolates_restart(self) -> None:
        disconnected: list[tuple[str, int]] = []
        handler_cancelled = asyncio.Event()

        async def _handler(**_kwargs: object) -> dict[str, object]:
            try:
                await asyncio.sleep(10.0)
                return {"outcome": "selected", "optionId": "allow-once"}
            except asyncio.CancelledError:
                handler_cancelled.set()
                raise

        client = self._make_client(
            PermissionPolicy.FORWARD,
            permission_handler=_handler,
            on_disconnect=lambda name, gen: disconnected.append((name, gen)),
        )
        try:
            with tempfile.TemporaryDirectory() as cwd:
                created = await client.new_session(cwd)
                old_gen = client.generation
                with self.assertRaises(AcpError):
                    await client.prompt(created["sessionId"], "crash_after_perm:go", timeout=5.0)
                self.assertTrue(handler_cancelled.is_set())
                self.assertEqual(disconnected, [("mock", old_gen)])

                # Restart works cleanly on a new generation.
                created2 = await client.new_session(cwd)
                self.assertGreater(client.generation, old_gen)
                res2 = await client.prompt(created2["sessionId"], "alive")
                self.assertIn("alive", res2.text)
        finally:
            await client.close()

    async def test_closed_client_cannot_be_resurrected(self) -> None:
        client = self._make_client()
        await client.start()
        self.assertTrue(client.is_running)
        await client.close()
        self.assertFalse(client.is_running)
        with self.assertRaises(AcpError):
            await client.start()
        with tempfile.TemporaryDirectory() as cwd:
            with self.assertRaises(AcpError):
                await client.new_session(cwd)
        self.assertFalse(client.is_running)


if __name__ == "__main__":
    unittest.main()
