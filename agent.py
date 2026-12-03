import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from mcp import ClientSession, StdioServerParameters, stdio_client

from prompt_loader import load_prompt

BASE_DIR = Path(__file__).parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
DEFAULT_MODEL = "google/gemini-2.0-flash-exp:free"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class AgentResult:
    """MCP tabanlı Agentic RAG çalıştırma sonucu."""

    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    prompt_version: str = ""


def _extract_text(content: Any) -> str:
    """LLM veya MCP içerik bloklarından düz metni çıkarır."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "\n".join(parts)
    return str(content or "")


def _mcp_tool_to_openai_schema(tool: Any) -> dict[str, Any]:
    """MCP Tool tanımını OpenAI/LangChain function-calling şemasına dönüştürür."""
    parameters = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    if not parameters:
        parameters = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": parameters,
        },
    }


def _collect_sources_from_tool_output(
    raw_output: str,
    seen_contents: set[str],
    sources: list[dict[str, Any]],
) -> int:
    """MCP search_manual çıktısındaki parçaları tekilleştirerek kaynak listesine ekler."""
    try:
        payload = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return 0

    results = payload.get("results")
    if not isinstance(results, list):
        return 0

    added = 0
    for item in results:
        if not isinstance(item, dict):
            continue
        text = str(item.get("content", "")).strip()
        if text and text not in seen_contents:
            seen_contents.add(text)
            sources.append({"id": len(sources) + 1, "content": text})
            added += 1
    return len(results)


class MCPAgentClient:
    """Standart MCP Server'a stdio üzerinden bağlanan Agentic RAG istemcisi."""

    def __init__(self, server_script: Path = MCP_SERVER_PATH) -> None:
        self.server_script = server_script
        self._exit_stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None
        self.openai_tools: list[dict[str, Any]] = []
        self._start_lock = asyncio.Lock()
        self._call_lock = asyncio.Lock()

    async def __aenter__(self) -> "MCPAgentClient":
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    async def start(self) -> None:
        """MCP sunucu alt sürecini başlatır ve tool listesini keşfeder."""
        async with self._start_lock:
            if self.session is not None:
                return

            stack = AsyncExitStack()
            try:
                server_params = StdioServerParameters(
                    command=sys.executable,
                    args=[str(self.server_script)],
                    env=os.environ.copy(),
                )
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(server_params)
                )
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                tools_result = await session.list_tools()

                self._exit_stack = stack
                self.session = session
                self.openai_tools = [
                    _mcp_tool_to_openai_schema(tool) for tool in tools_result.tools
                ]
            except Exception:
                await stack.aclose()
                raise

    async def close(self) -> None:
        """MCP oturumunu ve alt süreci temiz şekilde kapatır."""
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            finally:
                self._exit_stack = None
                self.session = None
                self.openai_tools = []

    async def ask(
        self,
        question: str,
        *,
        max_steps: int = 4,
    ) -> AgentResult:
        """Kullanıcı sorusunu MCP destekli ajan döngüsü ile yanıtlar."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key or api_key == "your_openrouter_api_key_here":
            raise ValueError(
                ".env dosyasında geçerli bir OPENROUTER_API_KEY bulunamadı."
            )

        if self.session is None:
            await self.start()

        assert self.session is not None

        model_name = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
        prompt_ver = os.getenv("PROMPT_VERSION", "v3")
        prompt_data = load_prompt(prompt_ver)

        llm = ChatOpenAI(
            model=model_name,
            openai_api_key=api_key,
            openai_api_base=OPENROUTER_BASE_URL,
            temperature=0.2,
        )
        llm_with_tools = llm.bind_tools(self.openai_tools) if self.openai_tools else llm

        messages: list[Any] = [
            SystemMessage(content=prompt_data["system_prompt"]),
            HumanMessage(content=question),
        ]
        sources: list[dict[str, Any]] = []
        seen_contents: set[str] = set()
        executed_calls: list[dict[str, Any]] = []

        for step in range(max_steps):
            response = await llm_with_tools.ainvoke(messages)
            messages.append(response)

            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                return AgentResult(
                    answer=_extract_text(response.content),
                    sources=sources,
                    tool_calls=executed_calls,
                    model=model_name,
                    prompt_version=prompt_data["version"],
                )

            for tc in tool_calls:
                tool_name = tc["name"]
                tool_args = tc.get("args") or {}
                tool_call_id = tc.get("id") or f"call_{step}_{tool_name}"

                async with self._call_lock:
                    mcp_result = await self.session.call_tool(tool_name, tool_args)
                raw_output = _extract_text(mcp_result.content)
                result_count = _collect_sources_from_tool_output(
                    raw_output, seen_contents, sources
                )
                executed_calls.append(
                    {
                        "name": tool_name,
                        "args": tool_args,
                        "result_count": result_count,
                    }
                )
                messages.append(
                    ToolMessage(
                        content=raw_output,
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )

        # Adım sınırı dolduysa toplanan gözlemlerle son bir yanıt üret
        final_response = await llm.ainvoke(messages)
        return AgentResult(
            answer=_extract_text(final_response.content),
            sources=sources,
            tool_calls=executed_calls,
            model=model_name,
            prompt_version=prompt_data["version"],
        )
