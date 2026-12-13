from arclet.entari.event.lifespan import Ready
from arclet.letoderea import on

from .._jsondata import get_default_model, set_default_model
from ..access import register_model_permissions
from ..config import global_model
from ..log import logger


@on(Ready)
async def check_config():
    await register_model_permissions()
    selected = global_model()
    if get_default_model() != selected:
        set_default_model(selected)
        if selected:
            logger.info(f"已更新全局默认模型: {selected}")
    if selected is None:
        logger.warning("没有权限等级为 1 的模型，无法设置全局默认模型")
