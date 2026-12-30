# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hide and refuse the MCP tools the owner turned off in Settings > Agents, and the prompts that read them. The list is installation-wide and read as the owner, so it works with or without a request."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from fastmcp.exceptions import PromptError, ValidationError
from fastmcp.server.middleware import Middleware
from pydantic import ValidationError as PydanticValidationError

from studio_mcp.errors import tool_error
from studio_mcp.prompts import PROMPT_REQUIRES
from studio_mcp.surface import text_without_nulls
from studio_mcp.tools import apps
from utils import mcp_access

TAG = "tool_disabled"


def disabled_message(name: str) -> str:
    return f"{name} is turned off in Unsloth Studio. The owner can turn it on in Settings > Agents."


class _Url(str):
    """Reads as itself but prints as ``<url>``: an invalid-argument error quotes its input's repr,
    and a URL can be signed."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "'<url>'"


def _unquotable(value: Any) -> Any:
    if isinstance(value, str):
        return _Url(value) if "://" in value else value
    if isinstance(value, dict):
        return {key: _unquotable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unquotable(item) for item in value]
    return value


async def _disabled() -> Optional[frozenset[str]]:
    return await asyncio.to_thread(mcp_access.disabled_tools)


def _off(name: str, disabled: Optional[frozenset[str]]) -> bool:
    return disabled is None or name in disabled


def _prompt_off(name: str, disabled: Optional[frozenset[str]]) -> list[str]:
    return sorted(tool for tool in PROMPT_REQUIRES.get(name, ()) if _off(tool, disabled))


def _holds_a_link(value: Any) -> bool:
    """Under any key: a misspelled ``url`` is refused, and quoted, too."""
    if isinstance(value, str):
        return "://" in value
    values = value.values() if isinstance(value, dict) else value
    return isinstance(value, (dict, list)) and any(map(_holds_a_link, values))


def _without_values(error: PydanticValidationError) -> str:
    """pydantic quotes the arguments it refuses, and an image link can be a signed one."""
    lines = [f"{error.error_count()} validation errors for {error.title}"]
    for detail in error.errors(include_url = False, include_context = False, include_input = False):
        lines += [".".join(map(str, detail["loc"])), f"  {detail['msg']} [type={detail['type']}]"]
    return "\n".join(lines)


class StudioToolAccess(Middleware):
    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        disabled = await _disabled()
        tools = [tool for tool in tools if not _off(tool.name, disabled)]
        if any(tool.name in apps.FACTS for tool in tools) and not await apps.any_shared():
            tools = [tool for tool in tools if tool.name not in apps.FACTS]
        return tools

    async def on_call_tool(self, context, call_next):
        from mcp_server import tool_names

        name = context.message.name
        # fastmcp reports unknown names.
        if name in tool_names() and _off(name, await _disabled()):
            raise tool_error(disabled_message(name), tag = TAG)
        if context.message.arguments:
            message = context.message.model_copy(
                update = {"arguments": _unquotable(context.message.arguments)}
            )
            context = context.copy(message = message)
        try:
            result = await call_next(context)
        except ValidationError as exc:
            cause = exc.__cause__
            arguments = context.message.arguments
            if isinstance(cause, PydanticValidationError) and _holds_a_link(arguments):
                raise ValidationError(_without_values(cause), log_level = exc.log_level) from None
            raise
        return text_without_nulls(result)

    async def on_list_prompts(self, context, call_next):
        prompts = await call_next(context)
        disabled = await _disabled()
        return [prompt for prompt in prompts if not _prompt_off(prompt.name, disabled)]

    async def on_get_prompt(self, context, call_next):
        name = context.message.name
        off = _prompt_off(name, await _disabled())
        if off:
            raise PromptError(
                f"[{TAG}] The {name} prompt needs {', '.join(off)}, turned off in Unsloth Studio. "
                "The owner can turn them on in Settings > Agents."
            )
        return await call_next(context)
