from arclet.alconna import Alconna, Args, MultiVar, Option, Subcommand, store_true
from arclet.entari import MessageChain, command, metadata
from arclet.entari.const import ITEM_MESSAGE_REPLY
from arclet.letoderea import BLOCK, Contexts
from entari_plugin_user import UserSession  # entari: plugin
from satori import At

from .._jsondata import set_default_model, set_user_model
from ..access import model_access
from ..config import current_model, get_model_config, get_model_list
from ..exception import ModelNotFoundError, NewSessionExistsError
from ..manager import LLMSessionManager
from ..utils import render_model_list, render_session_list, resolve_owner, resolve_session_owner, select_session

metadata(
    name="LLM 指令",
    author=[
        {"name": "RF-Tar-Railt", "email": "rf_tar_railt@qq.com"},
        {"name": "KomoriDev", "email": "mute231010@gmail.com"},
    ],
    version="0.1.0",
    description="LLM 工具箱插件的指令模块",
)


llm_alc = Alconna(
    "llm",
    Args["content?#内容", MultiVar(str)],
    Option("-m|--model", Args["model?#模型名称", str], dest="select_model", help_text="指定模型"),
    Option(
        "-n|--new",
        dest="new_opt",
        default=False,
        action=store_true,
        help_text="创建新会话",
    ),
    Subcommand("new", dest="new_cmd", help_text="创建新会话"),
    Subcommand("resume", Args["session_id?#会话ID", str], help_text="切换会话"),
    Subcommand("delete", Args["session_id?#会话ID", str], help_text="删除会话"),
    Subcommand(
        "session",
        Args["user_id?#指定用户", str | At],
        Option("-l|--list", help_text="查看会话列表"),
        help_text="查看当前会话信息",
    ),
    Subcommand(
        "switch",
        Args["model?#模型名称", str],
        Option("-l|--list", help_text="查看模型列表"),
        Option("-g|--global", dest="global_opt", action=store_true, default=False, help_text="切换全局默认模型"),
        help_text="查看或切换个人模型",
    ),
)

llm_alc.shortcut("ai", {"command": "llm", "fuzzy": True, "prefix": True})

llm_disp = command.mount(llm_alc, skip_for_unmatch=False)


@llm_disp.assign("new_cmd")
async def _(session: UserSession):
    try:
        new_session = await LLMSessionManager.create_new_session(session)
    except (NewSessionExistsError, ModelNotFoundError) as e:
        await session.send(str(e))
        return BLOCK

    await session.send(f"以创建并切换到新会话\n会话ID: {new_session.session_id}")
    return BLOCK


@llm_disp.assign("resume")
async def _(session: UserSession, session_id: command.Match[str]):
    if not session_id.available:
        selected = await select_session(session)
        if selected is None:
            return BLOCK

        session_id.result = selected

    switched = await LLMSessionManager.switch(resolve_session_owner(session), session_id.result)
    await session.send("切换成功" if switched else "未找到对应会话")
    return BLOCK


@llm_disp.assign("delete")
async def _(session: UserSession, session_id: command.Match[str]):
    if not session_id.available:
        selected = await select_session(session)
        if selected is None:
            return BLOCK

        session_id.result = selected
    owner = resolve_session_owner(session)
    info = await LLMSessionManager.get_current_session_info(owner)
    deleted = await LLMSessionManager.delete(owner, session_id.result)
    if deleted:
        rows = await LLMSessionManager.list_sessions(owner)
        if not rows:
            try:
                await LLMSessionManager.create_new_session(session)
            except ModelNotFoundError as e:
                await session.send(f"删除成功。{e}")
            else:
                await session.send("删除成功，已自动创建新会话")
        elif info and info["session_id"] == session_id.result:
            switched = await LLMSessionManager.switch(owner, rows[0].session_id)
            await session.send("删除成功，已切换到最近的会话" if switched else "删除成功，但未找到对应会话")
        else:
            await session.send("删除成功，当前会话列表：\n" + render_session_list(rows))
    else:
        await session.send("未找到对应会话")
    return BLOCK


@llm_disp.assign("session.list")
async def _(session: UserSession, user_id: command.Match[str | At]):
    target = user_id.result if user_id.available else None
    rows = await LLMSessionManager.list_sessions(await resolve_owner(session, target))

    if not rows:
        await session.send("暂无会话")
        return BLOCK

    await session.send(render_session_list(rows))
    return BLOCK


@llm_disp.assign("session", priority=20)
async def _(session: UserSession, user_id: command.Match[str | At]):
    target = user_id.result if user_id.available else None
    info = await LLMSessionManager.get_current_session_info(await resolve_owner(session, target))
    if info is None:
        await session.send("当前没有活动会话")
        return BLOCK

    created_at = info["created_at"].strftime("%Y-%m-%d %H:%M:%S")
    total_cost = info.get("total_cost")
    cost_line = f"累计费用: ${total_cost:.6f}" if total_cost is not None else "累计费用: 未统计"
    async with model_access(session):
        model = current_model() or "不可用"
    await session.send(
        "\n".join(
            [
                f"会话ID: {info['session_id']}",
                f"话题: {info['topic']}",
                f"使用模型: {model}",
                f"消息数: {info['message_count']}",
                f"累计 Token: {info['total_tokens']}",
                cost_line,
                f"创建时间: {created_at}",
            ]
        )
    )
    return BLOCK


@llm_disp.assign("switch", priority=20)
async def switch_model(
    session: UserSession,
    model: command.Match[str],
    list_opt: command.Query = command.Query("switch.list"),
    global_opt: command.Query[bool] = command.Query("switch.global_opt.value"),
):
    async with model_access(session):
        if list_opt.available or not model.available or model.result not in get_model_list():
            await session.send(render_model_list())
            return BLOCK

        conf = get_model_config(model.result)
        if global_opt.result:
            if conf.authority != 1:
                await session.send("全局默认模型的权限等级必须为 1")
                return BLOCK
            set_default_model(conf.name)
            await session.send(f"已切换全局默认模型为: {conf.name}")
        else:
            set_user_model(session.user_id, conf.name)
            await session.send(f"已切换个人模型为: {conf.name}")
    return BLOCK


@llm_disp.handle(priority=25)
async def main_chat(
    ctx: Contexts,
    session: UserSession,
    content: command.Match[MessageChain],
    new_opt: command.Query[bool] = command.Query("new_opt.value"),
    model: command.Query[str] = command.Query("select_model.model"),
):
    user_prompt = MessageChain([])

    if reply := ctx.get(ITEM_MESSAGE_REPLY):
        user_prompt += reply.origin.message

    if content.available:
        user_prompt += content.result

    if not user_prompt:
        resp = await session.prompt("需要我为你做些什么？")
        if not resp:
            await session.send("等待超时")
            return BLOCK
        user_prompt = resp

    try:
        answer = await LLMSessionManager.chat(
            user_prompt,
            session=session,
            ctx=ctx,
            model=model.result if model.available else None,
            new=new_opt.result,
        )
        if answer != "[END_OF_RESPONSE]":
            await LLMSessionManager.send_answer(session, answer, ctx)
    except ModelNotFoundError as e:
        await session.send(MessageChain(str(e)))
    except Exception as e:
        await session.send(MessageChain(str(e)))

    return BLOCK
