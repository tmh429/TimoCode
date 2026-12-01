"""通过显式配置的 stdio MCP 服务注册外部工具。"""

import json
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field, JsonValue

from timocode.llm.schemas import DataModel, ToolDefinition
from timocode.security.permissions import PermissionManager, PermissionRequest
from timocode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from mcp import ClientSession


class ServerConfig(DataModel):
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class MCPConfig(DataModel):
    mcpServers: dict[str, ServerConfig]


@dataclass(frozen=True)
class MCPTool:
    definition: ToolDefinition
    server: str
    remote_name: str
    session: "ClientSession"
    permissions: PermissionManager

    async def execute(self, arguments: dict[str, JsonValue]) -> ToolResult:
        await self.permissions.require(PermissionRequest(self.definition.name, {
            "server": self.server,
            "tool": self.remote_name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        }))
        result = await self.session.call_tool(self.remote_name, arguments=arguments)
        return ToolResult(
            content=result.model_dump_json(
                by_alias=True, include={"content", "structuredContent"}, exclude_none=True,
            ),
            is_error=result.isError,
        )


def _tool_name(server: str, name: str) -> str:
    label = f"mcp_{server}_{name}"
    normalized = re.sub(r"[^a-zA-Z0-9_-]", "_", label)
    if normalized == label and len(label) <= 64 and "_" not in server:
        return label
    suffix = sha256(json.dumps([server, name]).encode()).hexdigest()[:12]
    return f"{normalized[:51]}_{suffix}"


async def connect_tools(
    stack: AsyncExitStack, config_path: Path, cwd: Path, permissions: PermissionManager,
) -> list[Tool]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    try:
        config = MCPConfig.model_validate_json(config_path.read_bytes())
    except ValueError as error:
        raise ValueError(f"MCP 配置无效 {config_path}") from error

    tools: list[Tool] = []
    for server, config in config.mcpServers.items():
        try:
            params = StdioServerParameters(
                command=config.command, args=config.args, env=config.env, cwd=cwd,
            )
            streams = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(
                *streams, read_timeout_seconds=timedelta(seconds=30),
            ))
            await session.initialize()
            cursor = None
            seen_cursors: set[str] = set()
            while True:
                page = await session.list_tools(cursor=cursor)
                for remote in page.tools:
                    tools.append(MCPTool(
                        definition=ToolDefinition(
                            name=_tool_name(server, remote.name),
                            description=remote.description or f"{server} MCP 工具 {remote.name}",
                            parameters=remote.inputSchema,
                        ),
                        server=server, remote_name=remote.name, session=session,
                        permissions=permissions,
                    ))
                cursor = page.nextCursor
                if cursor is None:
                    break
                if cursor in seen_cursors:
                    raise ValueError("服务返回重复的工具分页游标")
                seen_cursors.add(cursor)
        except Exception as error:
            raise ValueError(f"MCP 服务 {server} 初始化或工具发现失败。{error}") from error
    return sorted(tools, key=lambda tool: tool.definition.name)
