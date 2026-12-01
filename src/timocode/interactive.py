"""连续对话循环及单轮执行，输入与模型请求顺序进行。"""

import sys
from collections.abc import Awaitable, Callable
from contextlib import closing
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.input import create_input
from prompt_toolkit.output import create_output

from timocode.agent.session import SessionError
from timocode.agent.session_runtime import AgentSession
from timocode.agent.context import ContextBudget
from timocode.agent.summarization import SummaryError
from timocode.llm.base import ProviderError
from timocode.security.workspace import Workspace
from timocode.skills import SkillCatalog
from timocode.terminal import TerminalRenderer


async def run_turn(session: AgentSession, prompt: str, renderer: TerminalRenderer) -> int:
    try:
        result = await session.run(prompt)
    finally:
        renderer.stop_activity()
        renderer.end_text()
        if session.trace_path is not None:
            renderer.info(f"[trace] {session.trace_path}")
        if session.trace_error is not None:
            renderer.error(session.trace_error)
    renderer.finish(result)
    return 0 if result.status == "completed" else 1


async def conversation_loop(
    session: AgentSession, *, new_session: Callable[[], Awaitable[AgentSession]],
    read_line: Callable[[], Awaitable[str]], renderer: TerminalRenderer,
    resume_session: Callable[[str], Awaitable[AgentSession]] | None = None,
    summary_budget: ContextBudget | None = None,
    skills: SkillCatalog | None = None,
) -> int:
    selected_skill: str | None = None
    while True:
        try:
            line = await read_line()
        except EOFError:
            return 0
        except KeyboardInterrupt:
            renderer.info("输入已取消。")
            continue
        text = line.strip()
        if not text:
            continue
        if text == "/exit":
            return 0
        if text == "/status":
            try:
                renderer.show_status(session)
            except (SessionError, OSError, ValueError) as error:
                renderer.error(f"状态读取失败。{error}")
            continue
        if text == "/new":
            try:
                replacement = await new_session()
            except (SessionError, OSError, ValueError) as error:
                renderer.error(f"新建会话失败，当前会话为 {session.session_id}。{error}")
                continue
            session = replacement
            selected_skill = None
            renderer.info(f"[session] {session.session_id}")
            renderer.info(f"[model] {session.model}")
            continue
        parts = text.split()
        if parts[0] == "/skill":
            if skills is None:
                renderer.error("当前交互入口未配置 Skill。")
                continue
            try:
                if len(parts) == 1:
                    renderer.info("可用 Skill · " + ("、".join(skills.names()) or "无"))
                elif len(parts) == 2 and parts[1] in skills.names():
                    selected_skill = parts[1]
                    renderer.info(f"下一条任务将使用 Skill {selected_skill}。")
                else:
                    raise ValueError("用法为 /skill 或 /skill <可用的 Skill 名称>。")
            except (OSError, ValueError) as error:
                renderer.error(str(error))
            continue
        if parts[0] == "/compact":
            try:
                if len(parts) > 2:
                    raise ValueError("参数过多")
                keep_recent_turns = int(parts[1]) if len(parts) == 2 else 2
                if keep_recent_turns < 1:
                    raise ValueError("保留回合数必须为正整数")
            except ValueError:
                renderer.error("用法为 /compact [保留回合数]，回合数必须为正整数，默认 2。")
                continue
            if summary_budget is None:
                renderer.error("当前交互入口未配置独立摘要预算。")
                continue
            try:
                await session.compact(summary_budget=summary_budget, keep_recent_turns=keep_recent_turns)
            except (SummaryError, ProviderError, SessionError, OSError, ValueError) as error:
                renderer.error(f"历史压缩失败。{error}")
            finally:
                renderer.stop_activity()
                renderer.end_text()
                if session.trace_path is not None:
                    renderer.info(f"[trace] {session.trace_path}")
                if session.trace_error is not None:
                    renderer.error(session.trace_error)
            continue
        if parts[0] == "/model":
            if len(parts) > 2:
                renderer.error("用法为 /model 或 /model <模型名称>。")
                continue
            if len(parts) == 2:
                try:
                    await session.set_model(parts[1])
                except (SessionError, OSError, ValueError) as error:
                    renderer.error(f"模型切换失败，当前模型为 {session.model}。{error}")
                    continue
            renderer.info(f"[model] {session.model}")
            continue
        if parts[0] == "/resume":
            if len(parts) != 2:
                renderer.error("用法为 /resume <会话ID>，会话 ID 可从 [session] 输出获取。")
                continue
            if resume_session is None:
                renderer.error("当前交互入口未配置会话恢复。")
                continue
            try:
                replacement = await resume_session(parts[1])
            except (SessionError, OSError, ValueError) as error:
                renderer.error(f"恢复失败，当前会话为 {session.session_id}。{error}")
                continue
            session = replacement
            selected_skill = None
            renderer.info(f"[session] {session.session_id}")
            renderer.info(f"[model] {session.model}")
            continue
        if text.startswith("/"):
            renderer.error("未知命令。可用命令为 /new、/resume、/model、/compact、/skill、/status 和 /exit。")
            continue
        # 输入文本保留原始缩进，strip 仅用于空白判断与命令识别。
        if selected_skill is not None and skills is not None:
            name, selected_skill = selected_skill, None
            try:
                line = skills.apply(name, line)
            except (OSError, ValueError) as error:
                renderer.error(str(error))
                continue
        await run_turn(session, line, renderer)


async def interact(
    session: AgentSession, *, new_session: Callable[[], Awaitable[AgentSession]],
    renderer: TerminalRenderer,
    resume_session: Callable[[str], Awaitable[AgentSession]] | None = None,
    summary_budget: ContextBudget | None = None,
) -> int:
    skills = SkillCatalog(Workspace(Path(session.snapshot.header.cwd)))
    with closing(create_input(stdin=sys.stdin)) as terminal_input:
        prompt = PromptSession(input=terminal_input, output=create_output(stdout=sys.stderr))
        return await conversation_loop(
            session, new_session=new_session,
            read_line=lambda: prompt.prompt_async("timo> "), renderer=renderer,
            resume_session=resume_session,
            summary_budget=summary_budget,
            skills=skills,
        )
