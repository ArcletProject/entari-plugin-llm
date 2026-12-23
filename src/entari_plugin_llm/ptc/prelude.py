PRELUDE_SOURCE = """\
def _ptc_make_facades(tool_call, session_call, help_call, dir_call):
    class _Tools:
        async def dir(self):
            return await dir_call("tools")

        async def help(self, target=None):
            return await help_call(target if target is not None else "tools")

        def __getattr__(self, name):
            async def invoke(*args, **kwargs):
                return await tool_call(name, list(args), kwargs)
            return invoke

    class _Session:
        async def dir(self):
            return await dir_call("session")

        async def help(self, target=None):
            return await help_call(target if target is not None else "session")

        def __getattr__(self, name):
            async def invoke(*args, **kwargs):
                return await session_call(name, list(args), kwargs)
            return invoke

    return _Tools(), _Session()


_ptc_tools, _ptc_session = _ptc_make_facades(
    ptc_tool_call,
    ptc_session_call,
    ptc_help,
    ptc_dir,
)
tools = _ptc_tools
session = _ptc_session
"""

RESTORE_SOURCE = """\
tools = _ptc_tools
session = _ptc_session
"""
