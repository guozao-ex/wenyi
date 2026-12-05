"""Magpie provider identity and connection tests."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pytest
from wenyi_core.config import Config
from wenyi_core.llm.configuration import ProviderConfig
from wenyi_core.llm.providers.magpie import USER_AGENT, MagpieClient
from wenyi_core.llm.registry import provider_spec


class TestMagpieProvider(unittest.TestCase):
    def test_provider_is_registered(self):
        self.assertEqual(provider_spec("magpie").kind, "magpie")
        self.assertEqual(provider_spec("magpie").client_class, "MagpieClient")

    def test_magpie_has_no_builtin_preset(self):
        with pytest.raises(ValueError, match="has no preset"):
            provider_spec("magpie").preset()

    def test_config_accepts_magpie_connection(self):
        cfg = Config.from_dict(
            {
                "llm": {
                    "providers": {"magpie": {"kind": "magpie"}},
                    "models": {"magpie/group/deepseek": {}},
                    "routes": {
                        op: {"model": "magpie/group/deepseek"} for op in Config().llm.routes
                    },
                }
            }
        )
        self.assertEqual(cfg.llm.providers["magpie"].kind, "magpie")

    def test_ensure_client_passes_magpie_headers(self):
        client = MagpieClient(ProviderConfig(kind="magpie"))
        with (
            patch.dict("os.environ", {"MAGPIE_API_KEY": "test-key"}),
            patch("openai.OpenAI") as openai_ctor,
        ):
            client._ensure_client()
            client._ensure_client()

        self.assertEqual(openai_ctor.call_count, 1)
        kwargs = openai_ctor.call_args.kwargs
        self.assertEqual(kwargs["base_url"], "https://magpie.edumark.work/v1")
        self.assertEqual(kwargs["api_key"], "test-key")
        self.assertEqual(kwargs["default_headers"], {"User-Agent": USER_AGENT})
        self.assertEqual(kwargs["default_headers"]["User-Agent"], "wenyi")

    def test_connection_base_url_override(self):
        client = MagpieClient(
            ProviderConfig(kind="magpie", base_url="http://127.0.0.1:9999/v1")
        )
        with (
            patch.dict("os.environ", {"MAGPIE_API_KEY": "test-key"}),
            patch("openai.OpenAI") as openai_ctor,
        ):
            client._ensure_client()
        self.assertEqual(openai_ctor.call_args.kwargs["base_url"], "http://127.0.0.1:9999/v1")


if __name__ == "__main__":
    unittest.main()
