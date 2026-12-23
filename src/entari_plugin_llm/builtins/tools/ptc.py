from arclet.entari import Session
from arclet.letoderea import Contexts

from entari_plugin_llm import SessionInfo, register_tool
from entari_plugin_llm.event import ToolExecutors
from entari_plugin_llm.ptc.session_runtime import get_ptc_runtime

EXECUTE_INSTRUCTION = """\
You are provided `ptc_execute` tool to execute Python code in a sandboxed environment.
The code can use `await` at the top level and should use `print(...)` to output results.
You can access tools and session information through the asynchronous facades `tools` and `session`.
Use `await tools.dir()` or `await tools.help("tools.name")` to explore available tools, and `await session.dir()` or
    `await session.help("session.name")` for session information.
Output may be truncated, and while errors can be caught, cancellations or budget overruns cannot be intercepted.
Avoid relying on built-in help or dir functions.

**notice**: Only tools authorized for programmatic calls (`allowed_callers` includes `programmatic`) are accessible
through `tools`; other tools remain available only as direct tool calls.
"""


@register_tool(instructions=EXECUTE_INSTRUCTION)
async def ptc_execute(
    session: Session, code: str, context: Contexts, executors: ToolExecutors, llm_session: SessionInfo | None = None
) -> str:
    """在沙箱环境中执行 Python 代码并调用工具。

    Args:
        session (Session): 当前会话对象
        code (str): 要执行的 Python 代码
        context (Contexts): 当前上下文对象
        executors (ToolExecutors): 可用工具执行器字典
        llm_session (SessionInfo | None): 可选的 LLM 会话信息

    Returns:
        str: 执行结果
    """
    rtm = get_ptc_runtime()
    if not rtm:
        return "PTC runtime not initialized"
    result = await rtm.execute(code, context=context, executors=executors, session=session, llm_session=llm_session)
    return result


RESET_INSTRUCTION = """\
You are provided `ptc_reset` tool to reset the PTC runtime environment.
This will clear all variables, imports, and state in the sandboxed environment.
Use this tool with caution, as it will remove all previous context and state.
"""


@register_tool(instructions=RESET_INSTRUCTION)
async def ptc_reset(llm_session: SessionInfo | None = None) -> str:
    """重置 PTC 运行时环境。

    Args:
        llm_session (SessionInfo | None): 可选的 LLM 会话信息

    Returns:
        str: 重置结果
    """
    rtm = get_ptc_runtime()
    if not rtm:
        return "PTC runtime not initialized"
    return await rtm.reset(llm_session=llm_session)
