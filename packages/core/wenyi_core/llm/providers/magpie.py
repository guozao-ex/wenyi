"""Magpie OpenAI-compatible gateway with Wenyi identity headers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..thinking import effort_control
from ..transport import Messages, ResolvedModel
from ._openai_compatible import (
    OpenAICompatibleBaseClient,
    base_request_kwargs,
    deep_merge,
)

DEFAULT_BASE_URL = "https://magpie.edumark.work/v1"
DEFAULT_API_KEY_ENV = "MAGPIE_API_KEY"
USER_AGENT = "wenyi"


class MagpieOptions(BaseModel):
    """Magpie gateway model options (OpenAI-compatible body with optional extras)."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    thinking: bool = False
    reasoning_effort: str = "high"
    extra_body: dict[str, Any] = Field(default_factory=dict)


def build_request_kwargs(
    model_config: ResolvedModel[MagpieOptions],
    messages: Messages,
    *,
    json_mode: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build Chat Completions arguments for the Magpie gateway."""
    kwargs = base_request_kwargs(model_config.model, messages, json_mode=json_mode)
    extra_body = dict(model_config.options.extra_body)
    if model_config.options.thinking:
        extra_body.setdefault("reasoning_effort", model_config.options.reasoning_effort)
    if extra_body:
        kwargs["extra_body"] = deep_merge({}, extra_body)
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return kwargs


class MagpieClient(OpenAICompatibleBaseClient[MagpieOptions]):
    """Magpie gateway transport with a stable non-SDK User-Agent."""

    thinking_control = effort_control("low", "medium", "high")
    default_base_url = DEFAULT_BASE_URL
    default_api_key_env = DEFAULT_API_KEY_ENV
    requires_api_key = True

    def _ensure_client(self) -> Any:
        """Create the SDK client with a Wenyi User-Agent for the Magpie gateway."""
        with self._client_lock:
            if self._client is None:
                from openai import OpenAI

                self.validate_credentials()
                api_key = self.api_key()
                self._client = OpenAI(
                    api_key=api_key or "no-key",
                    base_url=self.base_url,
                    timeout=self.cfg.timeout,
                    max_retries=0,
                    default_headers={"User-Agent": USER_AGENT},
                )
        return self._client

    def _build_request_kwargs(
        self,
        model_config: ResolvedModel[MagpieOptions],
        messages: Messages,
        *,
        json_mode: bool,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        return build_request_kwargs(
            model_config,
            messages,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )
