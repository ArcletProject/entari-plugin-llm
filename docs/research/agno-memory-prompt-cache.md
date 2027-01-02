# Agno 3.1.8 记忆注入与 Prompt Cache 友好用法调研

- 状态：调研笔记（已据此修改代码，实现说明见 §4.3）
- 日期：2027-01-02
- 版本：`agno 3.1.8`，本地源码位于 `.venv/Lib/site-packages/agno`
- 相关代码：`src/entari_plugin_llm/memory.py`、`src/entari_plugin_llm/service.py`、`src/entari_plugin_llm/config.py`
- 相关设计约定：`docs/superpowers/specs/2026-11-30-chat-history-tool-design.md`
- 官方文档来源：
  - <https://docs.agno.com/memory/overview>
  - <https://docs.agno.com/memory/agent/overview>
  - <https://docs.agno.com/memory/working-with-memories/overview>
  - <https://docs.agno.com/memory/best-practices>
  - <https://docs.agno.com/context/agent/overview>
  - <https://docs.agno.com/models/providers/native/anthropic/usage/prompt-caching>
  - <https://docs.agno.com/tools/reasoning_tools/memory-tools>
  - <https://docs.agno.com/examples/models/anthropic/prompt-caching-with-dynamic-block>
  - <https://docs.agno.com/examples/models/anthropic/prompt-caching-multi-block>
  - <https://agno.com/blog/llm-response-caching-in-agno>

## 0. 结论摘要

1. **Agno 3.1.8 只有一个内置的“自动注入记忆到上下文”开关：`add_memories_to_context`。**
   它把 `<memories_from_previous_interactions>` 直接追加到 **system message 尾部**（源码位置在 instructions / skills 之后），并同时承载 agentic memory 的 `<updating_user_memories>` 提示块。没有 `add_memory_to_context`、`enable_user_memories` 或“把记忆作为 user/tool message 注入”的 Agent 参数。
2. **只要启用了记忆（`memory_manager` / `update_memory_on_run` / `enable_agentic_memory` 任一），Agno 会把 `add_memories_to_context` 默认解析为 `True`。**
   所以当前插件即使没显式设置，也一直在往 system prompt 注入记忆。
3. **system message 在 message 列表最前面，而 prompt cache（OpenAI / Anthropic / Gemini / DeepSeek 等的自动前缀缓存）都依赖稳定前缀。**
   记忆每更新一次，system prompt 就变化一次，从 system 开始的后缀全部缓存失效；即使某轮没有新记忆，首次出现记忆时也会从“无记忆提示语”切换成记忆列表。
4. **3.1.8 可用且适合插件（`AsyncSqliteDb`）的手动 API：**
   - 读取：`await agent.aget_user_memories(user_id)` 或 `await memory_manager.aget_user_memories(user_id)`（`agent.get_user_memories` / `MemoryManager.get_user_memories` 是同步版，遇到 `AsyncSqliteDb` 不安全）。
   - 更新：`await memory_manager.acreate_user_memories(message=..., user_id=...)`、`await memory_manager.aupdate_memory_task(task=..., user_id=...)`、`await memory_manager.aoptimize_memories(...)`、或直接 `await db.upsert_user_memory(...)` / `await db.delete_user_memory(...)`。
   - 注入：可用 `agent.arun([原用户消息, Message(role="user", content=..., add_to_agent_memory=False)], ...)` 把动态记忆作为**当前用户消息之后**、本轮尾部的临时消息注入；system prompt 保持不动。不要设置 `temporary=True`：Agno 3.1.8 的 Gemini 适配器与 Fallback 模型会在发送前移除 `temporary=True` 的消息（详见 §4.3）。注意 Agno 会把 input 列表同时放进 `run_messages.extra_messages`，自动抽取记忆（`update_memory_on_run=True`）会把这些额外消息也送给记忆模型，因此需要过滤 `add_to_agent_memory=False` 的消息。
5. **推荐：**
   - **默认推荐方案 A**：显式 `add_memories_to_context=False`，保留自动记忆模式但改为手动读取 + 裁剪 + 以临时 user message 追加到本轮末尾。这样 system prompt / tools / 历史前缀保持稳定，记忆更新只改变本轮尾部。若要严格避免临时记忆消息进入自动抽取，可在 `LimitedMemoryManager` 中过滤 `add_to_agent_memory=False` 的消息，或改用手动 `acreate_user_memories(原始用户文本)`。
   - **Agentic 模式推荐方案 B**：`add_memories_to_context=False` + `enable_agentic_memory=True`，只保留工具（需要读记忆时另提供异步 `get_user_memories` 工具；`MemoryTools` 目前是同步 DB 实现，不适合插件的 `AsyncSqliteDb`）。缓存命中率最好，但模型必须主动调用工具，且 `update_user_memory` 每次触发嵌套 LLM 调用。插件最终实现仍把记忆快照放入尾部临时上下文，以保留无条件召回；仅把系统提示里的动态部分替换为静态使用说明，详见 §4.3。
   - **不建议默认继续方案 C（system 注入）**：除非记忆极少变化、或该模型/会话长度根本不触发前缀缓存，否则每次记忆更新都会重置缓存前缀。

## 1. Agno 3.x 用户记忆配置方式

### 1.1 核心参数与默认解析

本地 3.1.8 `Agent` 只有以下记忆相关字段（`.venv/Lib/site-packages/agno/agent/agent.py:130-141`）：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `memory_manager` | `None` | 自定义 `MemoryManager`（模型、DB、抽取指令、增删改开关） |
| `enable_agentic_memory` | `False` | 注册 `update_user_memory` 工具，由模型决定何时增删改记忆 |
| `update_memory_on_run` | `False` | 每轮自动抽取记忆（异步路径下作为后台 task 运行） |
| `add_memories_to_context` | `None` | 是否把已有记忆写入 system context；`None` 时自动解析 |

`set_memory_manager` 在 `agent.py:104-119` 的解析规则是：

```python
if agent.add_memories_to_context is None:
    agent.add_memories_to_context = (
        agent.update_memory_on_run or agent.enable_agentic_memory or agent.memory_manager is not None
    )
```

并且 `initialize_agent` 只要三者任一为真就调用 `set_memory_manager`（`.venv/Lib/site-packages/agno/agent/_init.py:484-485`）。因此插件设置 `memory_manager` 后，`add_memories_to_context` 必然为 `True`。

官方文档对应说明：

- “Choose a Memory Mode”表格：Automatic `update_memory_on_run=True`，Agentic `enable_agentic_memory=True`；两者同时启用时 agentic 优先，自动抽取被跳过（<https://docs.agno.com/memory/overview>）。
- 文档同样指出 `add_memories_to_context` 默认在启用记忆时解析为 True，并给出 `add_memories_to_context=False` 用于“只后台收集、不自动塞进上下文”（<https://docs.agno.com/memory/working-with-memories/overview>）。
- Production Best Practices 明确建议“默认用自动记忆”；agentic 模式每次更新会触发嵌套 LLM 调用，并加载全部已有记忆，记忆多时 token 会爆炸（<https://docs.agno.com/memory/best-practices>）。源码也体现这一点：agentic 模式的 `update_user_memory` 工具最终调用 `memory_manager.aupdate_memory_task(task, user_id)`，由 `MemoryManager` 再跑一次模型（`.venv/Lib/site-packages/agno/agent/_default_tools.py:54-67`、`.venv/Lib/site-packages/agno/memory/manager.py:528-567`）。
- 后台自动抽取确实不会与主模型调用串行阻塞，但运行结束前会等待/合并后台结果（async 路径：`.venv/Lib/site-packages/agno/agent/_managers.py:139-175`；`_run.py:1673-1681`）。文档也说成功完成会等待后台工作（<https://docs.agno.com/memory/agent/overview>）。

### 1.2 `MemoryManager` 自带开关

`MemoryManager.__init__` 默认值（`.venv/Lib/site-packages/agno/memory/manager.py:77-93`）：

- `add_memories=True`、`update_memories=True`
- `delete_memories=False`、`clear_memories=False`（注意类字段声明是 `True`，但构造函数默认是 `False`；实际实例以构造函数为准）

官方文档提醒：自动抽取暴露 add/update/delete，但不暴露 clear all；agentic 模式默认只允许创建/更新，需要 `MemoryManager(delete_memories=True, clear_memories=True)` 才能让工具删除/清空（<https://docs.agno.com/memory/overview>）。插件目前通过 `LimitedMemoryManager(model=..., db=..., max_memories=...)` 构建，未改这些开关（`src/entari_plugin_llm/memory.py:41-46`）。

### 1.3 Memory as context vs memory as tools

Agno 3.x 有两条路线：

- **Context 路线（默认）**：记忆直接进入 system prompt（见 §2）。
- **Tools 路线**：`enable_agentic_memory=True` 提供内置 `update_user_memory` 工具（`.venv/Lib/site-packages/agno/agent/_tools.py:273-274,420-421`），或把 `agno.tools.memory.MemoryTools` 作为普通 Toolkit 传入（`get_memories` / `add_memory` / `update_memory` / `delete_memory` / `think` / `analyze`；`.venv/Lib/site-packages/agno/tools/memory.py:13-64`）。官方推荐“只使用工具、不自动加载记忆”时用 `MemoryTools`（<https://docs.agno.com/memory/working-with-memories/overview>、<https://docs.agno.com/tools/reasoning_tools/memory-tools>）。
- 3.x 也有新的 `LearningMachine`（`learning=True` 等），其中可包含 `user_memory` store；源码注释明确警告不要和 `enable_agentic_memory=True` 同时使用，因为两者都会注册名为 `update_user_memory` 的工具（`.venv/Lib/site-packages/agno/agent/agent.py:133-136`）。插件当前没有使用 `LearningMachine`，暂不涉及。

## 2. 记忆进入 system prompt 的确切位置与 Prompt Cache 影响

### 2.1 System message 构造顺序

`get_system_message`（同步 `.venv/Lib/site-packages/agno/agent/_messages.py:917-1208`；异步 `aget_system_message` 在 `1213-1510` 左右，结构相同）按以下顺序拼字符串：

1. description / role / instructions
2. model instructions / markdown / datetime / location / name
3. tool instructions（`_messages.py:1070-1073`）
4. expected output / additional_context / skills
5. **`if agent.add_memories_to_context:` → `<memories_from_previous_interactions>`（`_messages.py:1095-1133`；异步 `1392-1433`）**
   - 有记忆时追加记忆列表和说明；
   - 无记忆时追加一句 `"You have the capability to retain memories ... but have not had any interactions with the user yet."`；
   - `if agent.enable_agentic_memory:` 的 `<updating_user_memories>` 说明块**也嵌套在这个 `if add_memories_to_context:` 里面**（`_messages.py:1123-1133`）。
6. session summary（`_messages.py:1135-1144`；如果 `add_session_summary_to_context=True`）
7. learnings / knowledge / model system prompt / output schema / session state

另外：

- 一旦显式传入 `agent.system_message`，整个默认构造流程直接短路，记忆和 agentic 提示都不会注入（`_messages.py:941-964`）。
- `get_run_messages` 把 system message 放在第一条（同步 `_messages.py:1924-1935`；异步 `2139-2150`）。`additional_input` 在 system 之后、**history 之前**（`_messages.py:1937-1963`）；历史随后（`_messages.py:1964-2005`）；直接传 `List[Message]` 作为 input 时列表追加在 **history 之后**（`_messages.py:2054-2079`；异步 `2269-2294`）。

### 2.2 为什么 system 注入会破坏前缀缓存

Agno 官方 Context Caching 文档的表述（<https://docs.agno.com/context/agent/overview#context-caching>）：

- provider 的缓存基于重复前缀；“Agno's context construction is designed to place the most likely static content at the beginning of the system message. If you wish to fine-tune this, the recommended approach is to manually set the system message.”
- 缓存只减少重复前缀的处理费用，前缀仍然要发送，不会缩短上下文。

Anthropic 适配器源码注释也强调前缀缓存语义：`_build_system` 把 agent 构造的 system message 作为第一个块（按 `cache_system_prompt` 缓存），`system_prompt_blocks` 之后追加，并写明“stable content first, dynamic per-request content later”（`.venv/Lib/site-packages/agno/models/anthropic/claude.py:615-649`）。工具定义也做了确定性排序以稳定缓存前缀（`.venv/Lib/site-packages/agno/models/base.py:602-614`）。`compact_now` 的注释甚至直接说明小跨度压缩会“discarding the prompt-cache prefix”（`.venv/Lib/site-packages/agno/agent/_messages.py:361-372`）。

对插件的直接影响（结合当前代码 `src/entari_plugin_llm/service.py:236-259`）：

- system prompt 是第一条消息；记忆在 system prompt 尾部。**自动模式每轮后台抽取可能新增/改写记忆** → 下一轮 system prompt 字符串变化 → system 以及其后的 tools/history/当前消息全部不再匹配前缀缓存。
- 即使记忆不变，从“无记忆”第一次变为“有记忆”时，system prompt 里的占位句会切换为 `<memories_from_previous_interactions>`，同样破坏前缀。
- 群聊按频道共享记忆（`config.py:87`）时，频道内任何用户的新消息都可能更新记忆，system prompt 变化更频繁。
- 插件已显式设置 `add_session_summary_to_context=False`（`service.py:242-243`），这点是缓存友好的；session summary 仍在 system builder 里（`_messages.py:1135-1144`），保持 False 可避免另一个动态 system 块。
- 还有两个与记忆无关但同样影响前缀的点：
  - `variables` / `extra_instructions` 目前直接拼进 `instructions`（`service.py:208-218`），若调用方逐轮传不同值，也会改写 system 前缀。
  - 配置了 `max_tool_calls_from_history` 时，Agno 会在每次构造上下文时裁剪历史里的旧工具调用（`_messages.py:1978-1980`），随着新 run 增加，保留的“最后 N 个工具调用”窗口会滑动，历史前缀也会变化；`strip_history_media` 预钩子还会原地改写历史消息（`history.py:24-31`、`service.py:257-259`）。这两项需要单独评估，不在本次记忆调研范围内。

### 2.3 插件当前配置的额外注意点

`LimitedMemoryManager` 试图只保留“最近更新”的 N 条（`src/entari_plugin_llm/memory.py:14-38`），但：

- `MemoryManager.get_user_memories` / `aget_user_memories` 直接取 DB 返回顺序（`.venv/Lib/site-packages/agno/memory/manager.py:174-200`、`125-161`）。
- SQLite 的 `get_user_memories` 只有传入 `sort_by` 才排序；`apply_sorting` 在 `sort_by is None` 时直接返回原 stmt（`.venv/Lib/site-packages/agno/db/sqlite/utils.py:26-59`、`.venv/Lib/site-packages/agno/db/sqlite/async_sqlite.py:2269-2272`）。管理器调用时没有传 `sort_by`。
- 因此 `_trim` 的 `memories[-max_memories:]` 只是截取数据库返回顺序的最后 N 条，未必是 `updated_at` 最近的 N 条。若要严格按“最近更新”裁剪，建议使用 `MemoryManager.search_user_memories(retrieval_method="last_n", limit=...)`（内部按 `updated_at` 排序，`manager.py:597-642,737-793`），或自己按 `updated_at` 排序。

## 3. Agno 3.1.8 可用 API 清单（手动读取、更新、注入）

### 3.1 手动读取记忆

- `Agent.aget_user_memories(user_id)` → 异步，委托 `memory_manager.aget_user_memories`（`.venv/Lib/site-packages/agno/agent/agent.py:1258-1262`、`.venv/Lib/site-packages/agno/agent/_managers.py:239-257`）。
- `Agent.get_user_memories(user_id)` → 同步版（`_managers.py:218-236`）。
- `MemoryManager.aget_user_memories(user_id)` / `get_user_memories(user_id)`（`.venv/Lib/site-packages/agno/memory/manager.py:174-200`）。
- `MemoryManager.search_user_memories(query=None, limit=None, retrieval_method="last_n"|"first_n"|"agentic", user_id=None)`（`manager.py:597-642`）。**只有同步版**；它内部用 `read_from_db` → `self.db.get_user_memories()`（同步，`manager.py:125-139`），且 `"agentic"` 检索内部再调用一次 LLM。没有 `asearch_user_memories`。对插件的 `AsyncSqliteDb` 不安全。
- 直接 DB 层：`await db.get_user_memories(user_id=...)`（`.venv/Lib/site-packages/agno/db/sqlite/async_sqlite.py:2209` 起），支持过滤/搜索/分页/排序参数。
- `LimitedMemoryManager` 已重写 `get_user_memories` / `aget_user_memories`（`src/entari_plugin_llm/memory.py:34-38`），所以通过 `await memory_manager.aget_user_memories(user_id)` 拿到的就是裁剪后的列表。

### 3.2 手动更新/删除记忆

对 `AsyncSqliteDb`（插件当前使用的 DB，`service.py:538`），应使用异步入口：

| 操作 | API | 位置 |
| --- | --- | --- |
| 从消息自动抽取并写库 | `await memory_manager.acreate_user_memories(message=..., user_id=..., agent_id=...)` | `manager.py:432-488` |
| 执行自然语言记忆管理任务（agentic 工具底层） | `await memory_manager.aupdate_memory_task(task=..., user_id=...)` | `manager.py:528-567` |
| 合并/摘要记忆 | `await memory_manager.aoptimize_memories(user_id=..., strategy=..., apply=...)` | `manager.py:868-939` |
| 清空某用户全部记忆 | `await memory_manager.aclear_user_memories(user_id=...)` | `manager.py:343-374` |
| 直接写入/更新单条 | `await db.upsert_user_memory(memory=UserMemory(...))` | `async_sqlite.py:2368` |
| 直接删除单条 | `await db.delete_user_memory(memory_id, user_id)` | `async_sqlite.py:2066` |

同步版 `create_user_memories` / `update_memory_task` / `optimize_memories` 遇到 `AsyncBaseDb` 会直接抛 `ValueError`（`manager.py:393-396`、`497-499`、`820-823`）。`add_user_memory` / `replace_user_memory` / `delete_user_memory` 只有同步实现（`manager.py:220-306`），内部直接调同步 `self.db.upsert_user_memory` / delete，因此不要配合 `AsyncSqliteDb` 使用。

`UserMemory` 字段：`memory`, `memory_id`, `topics`, `user_id`, `input`, `created_at`, `updated_at`, `feedback`, `agent_id`, `team_id`（`.venv/Lib/site-packages/agno/db/schemas/memory.py:9-22`）。

内置工具 `update_user_memory` 在 `enable_agentic_memory=True` 时注册，**不依赖 `add_memories_to_context`**（`_tools.py:273-274,420-421`；工具实现 `_default_tools.py:37-74`）。其参数是一个自然语言 `task: str`，最终调用 `MemoryManager.update_memory_task` / `aupdate_memory_task`，会再发起一次嵌套 LLM 调用来执行增删改。

`MemoryTools`（`agno.tools.memory.MemoryTools`）提供 `get_memories` / `add_memory` / `update_memory` / `delete_memory` / `think` / `analyze`，并可通过 `enable_*` 开关裁剪（`.venv/Lib/site-packages/agno/tools/memory.py:13-64`）。但它直接调用同步 `self.db.get_user_memories(...)`（`tools/memory.py:97-105`），且参数类型标注是 `BaseDb`；与插件的 `AsyncSqliteDb` 不兼容，需要自写异步工具或适配器。

### 3.3 在 system prompt 之外注入记忆

3.1.8 **没有**内置的“把记忆追加到 user/tool message”选项：`add_memories_to_context` 只控制 system prompt 中的那段文本；不存在 `add_memory_to_context` 或 `enable_user_memories`（在 3.1.8 源码中无匹配，Agent 字段见 `agent.py:130-141`）。可用的应用层注入方式如下：

#### 方式 1：尾部临时 user message（通用，推荐）

Agno 接受 `input: List[Message]`，并在 `get_run_messages` 中把这些消息追加到历史之后（同步 `_messages.py:2054-2079`；异步 `_messages.py:2269-2294`）。`Message` 提供：

- `add_to_agent_memory: bool = True`（`models/message.py:109-110`）：为 `False` 时不会进入持久化的 `run_response.messages`（`agent/_run.py:6181`、`agent/_response.py:658` 等过滤 `m.add_to_agent_memory`）。
- `temporary: bool = False`（`models/message.py:119-120`）：Agno 内部用它标记只发给模型、不进会话的临时消息（如 compaction summary、retry guidance，`compaction/compaction.py:707-740`、`models/base.py:267`）；但部分适配器会主动移除这种消息：Gemini（`models/google/gemini.py:580,635,695,753`）和 Fallback（`models/fallback.py:169-173`）调用 `Model._remove_temporary_messages`（`models/base.py:434-440`）。因此插件不使用 `temporary=True`，只用 `add_to_agent_memory=False` 排除持久化与自动记忆抽取。

因此可以构造：

```python
memory_msg = Message(
    role="user",
    content="<memories_from_previous_interactions>\n- ...\n</memories_from_previous_interactions>",
    add_to_agent_memory=False,
)
await agent.arun([user_message, memory_msg], ...)
```

消息顺序为：静态 system → 历史（前缀稳定）→ 当前用户消息 → `memory_msg`。system、工具、历史的前缀都不受记忆变化影响；把动态内容放在当前用户消息之后，下一轮缓存前缀仍能覆盖本轮用户消息（放在用户消息之前则会丢掉这部分缓存）。

**关键注意点（源码事实）：**

- input 列表里的每条消息也会进入 `run_messages.extra_messages`（`_messages.py:2060-2065`；异步 `2275-2280`）。
- 自动记忆模式 `update_memory_on_run=True` 时，`_managers.astart_memory_task` 会启动 `amake_memories`；它除了处理 `user_message`，还会把所有 `extra_messages` 解析后传给 `memory_manager.acreate_user_memories(messages=...)`（`.venv/Lib/site-packages/agno/agent/_managers.py:107-131`）。也就是说，**如果不处理，注入的记忆文本会被当作本轮对话内容再喂给记忆抽取模型**。
  - 规避 1（推荐）：在 `LimitedMemoryManager.acreate_user_memories` 里过滤掉 `add_to_agent_memory=False` 的消息，再调用 `super()`；`amake_memories` 传入的是原始 `Message` 对象，字段保留（`_managers.py:109-131`）。
  - 规避 2：自动模式改为 `update_memory_on_run=False`，由插件在后台/运行后对**原始用户文本**调用 `await memory_manager.acreate_user_memories(message=original_user_text, user_id=...)`。
  - 规避 3：agentic 模式（`enable_agentic_memory=True`）下自动抽取任务本身被跳过（`_managers.py:164-175`），不会出现该问题。
- `agent.additional_input` 也能传消息，但它在 message 列表中的位置是 **system 之后、history 之前**（`_messages.py:1937-1963`），动态内容会插在历史前缀之前，破坏缓存；不适合放每轮变化的记忆。
- 预钩子（`agent.pre_hooks`）在 `get_run_messages` 之前执行，可修改 `run_input.input_content`（`_run.py:466-484,874-893`；参数含 `run_input` / `run_context` / `user_id`，异步钩子会在 `arun` 中被 await，`_hooks.py:160-235`）。插件已经用 `pre_hooks=[strip_history_media]`（`service.py:257-259`）。可在预钩子里把 `run_input.input_content` 包装成上述 `[memory_msg, ...]` 列表，效果与在 `_stream_agent_events` 传列表相同；同样要注意 `extra_messages` 进入自动抽取的问题。

#### 方式 2：tool 结果（仅模型主动调用时）

Agno 不会在请求构造阶段自动注入一个“记忆 tool result”；工具结果只会在模型发起 tool call 后由 Agent 循环追加到当前轮消息末尾，因此天然不修改 system prompt，且追加位置在最尾部，缓存前缀保持稳定。可用的工具：

- 内置 `update_user_memory`（`enable_agentic_memory=True`），只负责增删改，不负责读取。
- `MemoryTools` 的 `get_memories`（需解决同步 DB 问题，见 §3.2），或插件自定义异步工具读取 `await memory_manager.aget_user_memories(run_context.user_id)`，必要时再做关键词/筛选。当前 3.1.8 没有内置的 agent 记忆搜索工具；`MemoryManager.search_user_memories` 只有同步实现。

#### 方式 3：Anthropic 专属的 `system_prompt_blocks` 动态块

如果只针对 Claude 原生适配器，`Claude` 模型支持：

- `cache_system_prompt: Optional[bool] = False`：控制 agent 构造的整个 system message 是否加 `cache_control`（`models/anthropic/claude.py:142`、`utils/models/claude.py:531-562`）。
- `cache_tools: bool = False`：给最后一个工具加 `cache_control`（`claude.py:144,610-613`）。
- `extended_cache_time`、`SystemPromptBlock(cache=..., ttl=...)` 多块缓存；`system_prompt_blocks` 可以是每请求求值的零参 callable，动态块设 `cache=False` 就追加在已缓存静态块之后，不会使其失效（`claude.py:76-93,145-151,615-649`；官方文档 <https://docs.agno.com/models/providers/native/anthropic/usage/prompt-caching>、<https://docs.agno.com/examples/models/anthropic/prompt-caching-with-dynamic-block>）。

但这是 Claude 原生适配器专属能力，不能覆盖插件的 OpenAI 兼容/DeepSeek/Gemini 等 provider；插件当前 `model_factory` 会把 `ScopedModel.extra` 中匹配模型构造参数的键传给模型构造函数（`model_factory.py:754-786`），所以 Anthropic 模型可以通过 `extra: {cache_system_prompt: true, cache_tools: true}` 启用缓存。注意 Anthropic 缓存有最小 token 数（文档示例提示 1024 tokens，<https://docs.agno.com/examples/models/anthropic/prompt-caching-multi-block>），且 Anthropic 适配器只有在 `cache_system_prompt=True` 时才会给 agent-built system 块加缓存标记（默认 `False`）。

## 4. 方案对比与插件建议

### 4.1 对比

| 维度 | A：`add_memories_to_context=False` + 手动尾部临时 user message | B：agentic tools only（`add_memories_to_context=False` + `enable_agentic_memory=True` + 读取工具） | C：保持 system 注入（当前行为） |
| --- | --- | --- | --- |
| system prompt 稳定性 | 高；记忆完全不进 system | 高；连 agentic 提示块也被关闭 | 低；每次记忆变动都改 system |
| 缓存前缀 | system/tools/history 前缀稳定，只有尾部本轮消息变 | system/tools/history 前缀最稳定，工具结果追加尾部 | 记忆一变，system 之后全部失配 |
| 记忆自动可见 | 是；每轮自动出现在当前用户消息旁 | 否；模型需要调用读取工具 | 是；每轮 system 内 |
| 自动抽取开销 | 保持 `update_memory_on_run` 行为；注意 extra_messages 过滤 | 不自动抽取；由 `update_user_memory` 触发嵌套 LLM，按次计费 | 相同 |
| 工具定义数量/行为 | 不变 | 增加 `update_user_memory`（+ 读取工具）；模型可能不调用 | 增加 `update_user_memory`（仅 agentic） |
| 实现复杂度 | 中：读取+格式化+临时消息；若严格还需过滤抽取 | 中：需写异步读取工具/适配 MemoryTools | 低（现状） |
| 主要风险 | input 列表进入 extra_messages；临时消息在暂停/续跑 `acontinue_run` 时不会持久化（若需要跨暂停保留需另行处理） | 模型不主动查记忆则个性化下降；agentic 更新 token 成本（文档 best-practices） | 缓存命中差、system token 随记忆增长、无上限（插件已自加 50 条裁剪但顺序未必准确） |

### 4.2 推荐实现（不修改代码，仅给出方案）

1. **记忆启用时始终显式设置 `agent_kwargs["add_memories_to_context"] = False`**。
   这同时关闭 system 中的记忆列表和 `<updating_user_memories>` 提示块（`_messages.py:1095-1133`），但不会关闭 `update_user_memory` 工具注册（`_tools.py:273-274,420-421`）。当前插件依赖默认解析导致 system 注入，这是缓存命中的主要阻碍。

2. **`auto` 模式采用方案 A：**
   - 在执行 `agent.arun` 前，用 `await memory_manager.aget_user_memories(user_id)` 获取记忆（已含 `LimitedMemoryManager` 裁剪；建议同时修正裁剪顺序为按 `updated_at` 排序，或改用 `search_user_memories(..., retrieval_method="last_n", limit=...)` 的同步逻辑自实现异步版）。
   - 将记忆格式化为 `<memories_from_previous_interactions>` 文本；无记忆时不追加任何消息（避免无意义的动态尾部）。
   - 以 `Message(role="user", content=..., add_to_agent_memory=False)` 追加在 `[原用户消息, memory_msg]` 列表末尾传给 `agent.arun`（不要设置 `temporary=True`，原因见 §3.3；也可以通过异步 `pre_hook` 包装 `run_input.input_content`，插件已有 pre_hooks 位置）。
   - 在 `LimitedMemoryManager.acreate_user_memories` 中过滤 `add_to_agent_memory=False` 的消息，避免 `amake_memories` 把记忆上下文再喂给抽取模型（`_managers.py:107-131`）；或者改用后台对原始用户文本调用 `acreate_user_memories`。
   - 保留 `enable_session_summaries=True` 但继续 `add_session_summary_to_context=False`；不要把逐轮变量塞进 `instructions`（`service.py:208-218`），否则即使记忆移出 system 仍会破坏 system 前缀。

3. **`agentic` 模式采用方案 B：**
   - `add_memories_to_context=False` + `enable_agentic_memory=True` + 若需要模型读取现有记忆，增加自定义异步 `get_user_memories` 工具（内部 `await memory_manager.aget_user_memories(run_context.user_id)`）。
   - 不直接使用 `MemoryTools` 除非改成异步 DB 实现（当前 `tools/memory.py:105` 同步调用与 `AsyncSqliteDb` 不兼容）。
   - 如还需要按需检索，可用 `db.get_user_memories(user_id=..., search_content=...)` 或自行过滤/排序；不要调用同步 `search_user_memories` 配 `AsyncSqliteDb`。
   - 继续使用较便宜的 memory manager 模型并设置 `tool_call_limit`（文档 best-practices 策略 2/5）。

4. **方案 C 仅作为显式回退/可选项**：
   - 若某些场景下必须让记忆无条件出现在 system prompt（例如模型不擅长工具调用、或对话远短于缓存收益），可以保留 `add_memories_to_context=True`，但应明确这是以缓存命中率为代价；此时至少应保证记忆列表按稳定顺序输出、避免频繁重排，并继续用 `LimitedMemoryManager` 限制数量。
   - 可以观察/验证缓存效果：Agno 的 Anthropic 指标 `metrics.cache_read_tokens` / `cache_write_tokens`（`models/anthropic/claude.py:1323-1324`；插件 `pricing.py:94-99` 已在计费里读取）；OpenAI 自动缓存无需客户端开关（<https://agno.com/blog/llm-response-caching-in-agno>）。注意 Anthropic 需显式 `cache_system_prompt=True`（且前缀达到最小 token 数）才会实际写入缓存。

5. **与仓库既有设计约定的一致性**：
   `docs/superpowers/specs/2026-11-30-chat-history-tool-design.md:12-14` 已指出“把动态上下文拼进 user message 会进入历史、每轮累积”、`58` 要求“system prompt、角色和工具定义不随轮次变化”，`75` 明确反目标“不能在 system prompt 或每轮 user prompt 里自动塞最近消息”，`626,787` 要求静态指令只加一次以保持可缓存。按此约定，记忆更适合作为**尾部临时消息（方案 A）**或**按需工具结果（方案 B）**，而不是继续放进 system prompt；但方案 A 需解决“临时消息不进入持久化历史、也不进入自动记忆抽取”的两个源码细节，方案 B 需接受工具调用带来的召回延迟和 agentic 更新成本。

### 4.3 本次实现落地（代码已改）

最终实现与上述“临时消息”建议有两处按源码事实做的调整：

1. **不用 `temporary=True`**。Agno 3.1.8 的 Gemini 适配器（`models/google/gemini.py:580,635,695,753`）与 Fallback 模型（`models/fallback.py:169-173`）会在发送前移除 `temporary=True` 的消息（`models/base.py:434-440`），用了会导致这些 provider 直接看不到动态上下文/记忆。插件只设置 `add_to_agent_memory=False`：Agno 持久化 `run_response.messages` 时会过滤掉它（`agent/_run.py:6181` 等），同时不影响任何模型请求。
2. **动态上下文追加在当前用户消息之后，而不是之前**。请求 1 为 `[system, history, user, ephemeral]`；请求 2 为 `[system, history, user, assistant, next_user, ephemeral]`，前缀可以共享到上一轮 `user`。若放在 `user` 之前，`ephemeral` 不持久化，下一轮会缺少它，导致从历史末尾起就无法命中缓存。

落地内容：

- `service.py`：`instructions` 只保留基础提示词、旁观提示、agentic 静态提示和 `always` skills；`extra_instructions`、`variables` 与记忆快照合并为动态上下文，作为 `Message(role="user", content=..., add_to_agent_memory=False)` 追加在本轮输入消息之后。`Agent` 始终显式设置 `add_memories_to_context=False`。
- `memory.py`：`LimitedMemoryManager` 按 `(updated_at, memory_id)` 稳定排序后裁剪最近 N 条；重写 `create_user_memories` / `acreate_user_memories`，过滤 `add_to_agent_memory=False` 的消息，避免自动抽取把动态上下文/记忆快照当作对话内容；提供 `format_memory_context` 与异步 `load_memory_context`。`auto` 模式仍自动抽取；`agentic` 模式保留 `enable_agentic_memory=True`，系统提示加入静态 `<updating_user_memories>` 说明，并在尾部上下文保留记忆快照以保证无条件召回。
