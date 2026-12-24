"""Unit tests for acp_mcp configuration, JSON-RPC framing, and CLI parsing."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from acp_mcp import (
    AgentConfig,
    ConfigError,
    JsonRpcError,
    PARSE_ERROR,
    PermissionPolicy,
    build_parser,
    decode_message,
    encode_message,
    load_config,
    parse_agent_spec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class JsonRpcCodecTests(unittest.TestCase):
    def test_invalid_utf8_raises_parse_error(self) -> None:
        with self.assertRaises(JsonRpcError) as ctx:
            decode_message(b"\xff\xfe")
        self.assertEqual(ctx.exception.code, PARSE_ERROR)

    def test_non_finite_constants_rejected_on_decode_and_encode(self) -> None:
        for raw in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.assertRaises(JsonRpcError) as ctx:
                decode_message(raw)
            self.assertEqual(ctx.exception.code, PARSE_ERROR)
        with self.assertRaises(ValueError):
            encode_message({"a": float("nan")})
        with self.assertRaises(ValueError):
            encode_message({"a": float("inf")})


class ConfigTests(unittest.TestCase):
    def test_default_falls_back_to_opencode(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ACP_MCP_CONFIG", None)
            cfg = load_config()
        self.assertIn("opencode", cfg.agents)
        self.assertEqual(cfg.default_agent, "opencode")
        self.assertEqual(cfg.permission_policy, PermissionPolicy.FORWARD)
        self.assertEqual(cfg.agents["opencode"].command, "opencode")
        self.assertEqual(cfg.agents["opencode"].args, ("acp",))

    def test_config_example_json_loads_with_forward_default(self) -> None:
        cfg = load_config(REPO_ROOT / "config.example.json")
        self.assertEqual(cfg.permission_policy, PermissionPolicy.FORWARD)
        self.assertIn("opencode", cfg.agents)

    def test_parse_agent_spec(self) -> None:
        agent = parse_agent_spec("coder=opencode acp --foo bar")
        self.assertEqual(agent.name, "coder")
        self.assertEqual(agent.command, "opencode")
        self.assertEqual(agent.args, ("acp", "--foo", "bar"))

    def test_parse_agent_spec_invalid_matrix(self) -> None:
        for bad in ("no-equals", "=cmd", "name=   ", "name='unclosed", "name=''"):
            with self.subTest(spec=bad):
                with self.assertRaises(ConfigError):
                    parse_agent_spec(bad)

    def test_permission_policy_parse_matrix(self) -> None:
        for bad in (123, True, [], {}):
            with self.subTest(value=bad):
                with self.assertRaises(ConfigError):
                    PermissionPolicy.parse(bad)
        with self.assertRaises(ConfigError):
            PermissionPolicy.parse("bogus")
        self.assertEqual(PermissionPolicy.parse(None), PermissionPolicy.FORWARD)

    def test_timeout_matrix_rejects_invalid_and_non_finite(self) -> None:
        for bad in (0, -1, True, False, "30", 10**400, float("nan"), float("inf"), float("-inf")):
            with self.subTest(timeout=bad):
                with self.assertRaises(ConfigError):
                    load_config(cli_agents=["a=echo"], default_timeout_seconds=bad)  # type: ignore[arg-type]

    def test_load_from_file_and_cli_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "default_agent": "alpha",
                        "permission_policy": "reject",
                        "default_timeout_seconds": None,
                        "mcp_servers": [{"name": "global", "command": "echo"}],
                        "agents": {
                            "alpha": {
                                "command": "echo",
                                "args": ["hi"],
                                "description": "Alpha agent",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_config(cfg_path, permission_policy="allow_always")
            self.assertEqual(cfg.default_agent, "alpha")
            self.assertEqual(cfg.permission_policy, PermissionPolicy.ALLOW_ALWAYS)
            self.assertEqual(cfg.default_timeout_seconds, 300.0)
            self.assertEqual(cfg.resolve_agent().name, "alpha")
            self.assertEqual(cfg.effective_mcp_servers(cfg.agents["alpha"]), [{"name": "global", "command": "echo"}])

    def test_load_invalid_utf8_and_non_finite_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe")
            with self.assertRaises(ConfigError):
                load_config(bad_utf8)

            nan_cfg = Path(tmp) / "nan.json"
            nan_cfg.write_text('{"default_timeout_seconds": Infinity}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(nan_cfg)

    def test_load_rejects_empty_agent_name_and_empty_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "empty_name.json"
            cfg_path.write_text('{"agents": {"  ": {"command": "echo"}}}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(cfg_path)
        with self.assertRaises(ConfigError):
            load_config(cli_agents=["a=echo"], default_agent="")

    def test_invalid_default_agent_raises(self) -> None:
        with self.assertRaises(ConfigError):
            load_config(cli_agents=["a=echo"], default_agent="missing")

    def test_to_summary_redacts_mcp_server_secrets(self) -> None:
        agent = AgentConfig(
            name="a",
            command="echo",
            mcp_servers=[
                {
                    "name": "docs",
                    "command": "node",
                    "env": {"API_KEY": "super-secret"},
                    "headers": [{"name": "Authorization", "value": "Bearer xyz"}],
                }
            ],
        )
        summary = agent.to_summary()
        self.assertEqual(summary["mcp_servers"][0]["env"], {"API_KEY": "<redacted>"})
        self.assertEqual(
            summary["mcp_servers"][0]["headers"],
            [{"name": "Authorization", "value": "<redacted>"}],
        )

    def test_cli_parser_accepts_expected_flags(self) -> None:
        args = build_parser().parse_args(
            ["--agent", "a=echo hi", "--default-agent", "a", "--permission-policy", "reject", "--timeout", "12"]
        )
        self.assertEqual(args.default_agent, "a")
        self.assertEqual(args.permission_policy, "reject")
        self.assertEqual(args.timeout, 12.0)


if __name__ == "__main__":
    unittest.main()
