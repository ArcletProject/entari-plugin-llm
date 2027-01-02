# entari-plugin-llm

entari-plugin-llm 是一个用于 Entari 框架的 LLM（大语言模型）插件，提供对话、函数调用（Tool Call）、会话管理、视觉输入以及若干内置实用工具（如图像识别、网页处理等）。

插件默认使用 [Agno](https://github.com/agno-agi/agno) 的原厂模型适配器：OpenAI 兼容端点走 `OpenAIChat` / `OpenAILike`，Anthropic、Gemini、DashScope、Bedrock 等走各自的原生 SDK。LiteLLM 仅作为长尾 provider 的可选兜底，不再是核心依赖。

## 主要特性

- 基于 Agno 原生适配器的聊天能力（支持流式与非流式）。
- 支持“函数调用”机制（Tool Call），可以把插件内的订阅函数自动注册为 LLM 可调用的工具。
- 会话与上下文持久化（使用 Agno 的 SQLite 会话存储）。
- 可选的数据库聊天记录与 `chat_history` 工具，支持按时间、消息 ID 和引用查询当前频道记录。
- 支持视觉（image）输入的模型调用（可通过 `vision` 显式声明）。
- 支持 Agno 原生 Skills：按模型或全局启用，`auto` 按需加载，`always` 直接注入格式约束。
- 支持程序化工具调用（PTC）：在隔离的 WASM Python 环境中组合已授权工具，并可按开关访问当前会话 API。
- 兼容旧版 LiteLLM 风格的 `provider/model` 模型名，升级后配置无需立即改写。
- 可配置的模型/提示/工具调用策略，通过 `Config` 加载与热重载（ConfigReload）。

## 要求

- Python >= 3.11
- PTC 沙箱需要 Python >= 3.12，并需单独安装可选依赖：

  ```bash
  pip install "entari-plugin-llm[ptc]"
  ```

- 依赖见 `pyproject.toml` 中的 `dependencies`（推荐使用 pdm 或 uv 等现代包管理器）。
- 核心依赖已包含 `openai`，因此 OpenAI 以及所有 OpenAI 兼容端点开箱可用。
- 其他原厂 SDK 按需安装：

  ```bash
  pip install "entari-plugin-llm[anthropic]"   # Claude
  pip install "entari-plugin-llm[google]"      # Gemini / Vertex AI
  pip install "entari-plugin-llm[aws-bedrock]" # AWS Bedrock
  pip install "entari-plugin-llm[mistral]"     # Mistral
  pip install "entari-plugin-llm[cohere]"      # Cohere
  pip install "entari-plugin-llm[groq]"        # Groq
  pip install "entari-plugin-llm[ollama]"      # Ollama
  pip install "entari-plugin-llm[cerebras]"    # Cerebras
  ```

- 费用估算（可选）：

  ```bash
  pip install "entari-plugin-llm[pricing]"
  ```

  该可选依赖组包含 [`genai-prices`](https://github.com/pydantic/genai-prices)。插件会优先使用 provider 返回的 `RunOutput.metrics.cost`；只有 provider 没有返回费用时，才用 `genai-prices` 按 token 数估算。未安装时仍会正常统计 token，费用显示为“未统计”。

- 长尾 provider 可以继续使用 LiteLLM 兜底：

  ```bash
  pip install "entari-plugin-llm[litellm]"
  ```

  该可选依赖组包含 `litellm` 与 `mcp`。未安装时插件仍可正常加载；只有实际用到未适配的 provider 时才会提示安装。

## 快速开始

1. 克隆仓库：

  ```powershell
  git clone https://github.com/ArcletProject/entari-plugin-llm.git
  cd entari-plugin-llm
  ```

2. 安装依赖（使用 pdm，或使用 pip 在虚拟环境中安装）：

  ```powershell
  pdm sync
  # 或者使用 uv：
  uv sync
  ```

3. 运行本地示例（运行 Entari 应用）：

  ```powershell
  python main.py
  ```

说明：`main.py` 通过 `Entari.load("")` 加载当前目录下的 Entari 配置并启动服务 —— 在实际部署时请提供合适的配置文件与环境变量（例如模型的 API key、base_url 等）。

## 配置模型

每个模型都可以单独设置 `provider`、`api_key`、`base_url`、`vision` 与 `extra`；未设置时回退到全局 `api_key` / `base_url`。

```yaml
entari_plugin_llm:
  api_key: ${OPENAI_API_KEY}
  base_url: https://api.openai.com/v1
  models:
    - name: gpt-4o

    - name: deepseek-chat
      provider: deepseek
      api_key: ${DEEPSEEK_API_KEY}

    - name: kimi-k2
      provider: moonshot
      api_key: ${MOONSHOT_API_KEY}

    - name: glm-4.5
      provider: zhipu
      api_key: ${ZHIPU_API_KEY}

    - name: qwen-plus
      provider: dashscope
      api_key: ${DASHSCOPE_API_KEY}

    - name: Qwen/Qwen2.5-VL-72B-Instruct
      provider: siliconflow
      api_key: ${SILICONFLOW_API_KEY}
      vision: true

    - name: claude-sonnet-4
      provider: anthropic
      api_key: ${ANTHROPIC_API_KEY}

    - name: gemini-2.5-pro
      provider: google
      api_key: ${GOOGLE_API_KEY}

    - name: my-gateway-model
      provider: openai-compatible
      base_url: https://gateway.example.com/v1
      api_key: ${GATEWAY_API_KEY}

    - name: local-model
      provider: vllm
      base_url: http://localhost:8000/v1

    - name: llama3.2
      provider: ollama
      base_url: http://localhost:11434
```

### provider 解析顺序

1. 显式配置的 `provider`。
2. 旧版 LiteLLM 风格的 `provider/model` 前缀（如 `deepseek/deepseek-chat`、`anthropic/claude-sonnet-4`）。
3. `base_url` 的域名（如 `api.deepseek.com`、`api.siliconflow.cn`）。
4. 模型名前缀（如 `gpt-`、`claude-`、`gemini-`、`qwen`、`deepseek`、`kimi`）。
5. 未识别且配置了自定义 `base_url` 时，使用 `OpenAILike` 作为通用 OpenAI 兼容端点。
6. 其余情况回退到 LiteLLM。

常用 provider 名称：`openai`、`openai-compatible`、`anthropic`、`google`、`vertexai`、`dashscope`、`deepseek`、`siliconflow`、`moonshot`、`groq`、`openrouter`、`xai`、`together`、`fireworks`、`perplexity`、`sambanova`、`cerebras`、`nebius`、`mistral`、`cohere`、`ollama`、`vllm`、`lmstudio`、`zhipu`、`minimax`、`volcengine`、`hunyuan`、`stepfun`、`yi`、`baichuan`、`sensenova`、`qianfan`、`spark`、`aws-bedrock`、`litellm`。

### 旧配置迁移

旧的 LiteLLM 模型名可以直接保留，插件会在工厂中解析前缀并映射到原生适配器：

```yaml
models:
  - name: deepseek/deepseek-chat   # 等价于 provider: deepseek + name: deepseek-chat
  - name: anthropic/claude-sonnet-4
```

如果某个 provider 没有原生适配器，或原生 SDK 未安装但 LiteLLM 已安装，插件会自动降级到 LiteLLM。

### 视觉能力

Agno 没有统一的能力查询接口，因此插件使用以下规则：

- `vision: true` / `vision: false` 优先，适合显式覆盖。
- 未设置时根据 provider 与模型名推断；无法识别时按不支持处理。
- 常见视觉模型（`gpt-4o`、`claude-3/4`、`gemini`、`*-vl`、`glm-4v`、`kimi-latest` 等）会被自动识别。

### 技能（Skills）

插件使用 Agno 原生的 `Skills` / `LocalSkills`。技能是独立的 `SKILL.md` 目录，不需要把大段提示词复制进 `entari.yml`。

```yaml
entari_plugin_llm:
  # 全局默认技能，所有未单独配置 skills 的模型都会继承
  skills:
    - xml-output

  models:
    - name: gpt-4o
      # 覆盖全局技能；空列表 [] 表示该模型关闭所有技能
      skills:
        - name: xml-output
          mode: always
        - ./my-skills
```

支持两种模式：

- `auto`（默认）：Agno 只在系统提示中放入技能名称与描述，模型需要时通过 `get_skill_instructions` 工具加载完整指令；同时提供 reference 与 script 工具。
- `always`：插件把该技能的完整指令直接拼进系统提示，适合“每次回答都必须遵守”的输出格式约束。

技能在系统提示、自动加载元数据与预加载指令中始终按技能名（`skill.name`）字母序排列，不受目录遍历顺序影响，避免无意义的 prompt cache 失效。

内置技能：

- `xml-output`：要求模型返回单个、转义正确的 XML 文档，默认根节点为 `<result>`。

自定义技能可以指向包含 `SKILL.md` 的单个技能目录，或包含多个技能子目录的父目录。技能不需要额外依赖；未启用时不会向 Agent 注入任何 skill 工具或提示。

注意：`always` 只是把指令放进系统提示，仍然是提示词约束，不是 XML Schema 校验。如果 XML 需要被程序严格解析，建议继续使用 structured output 生成数据，再自行序列化为 XML，或对模型输出做校验与重试。

### 长期记忆与会话维护

```yaml
entari_plugin_llm:
  memory:
    enabled: false          # 是否启用长期记忆
    mode: auto              # auto：每轮后台抽取；agentic：由模型主动调用工具
    model: null             # 抽取记忆用的模型别名，null 复用当前模型
    max_memories: 50        # 注入上下文的记忆条数上限（按最近更新排序），0 表示不限
  session_ttl_days: 30      # 超过多少天未触发的会话会被删除，null / 0 关闭
  strip_history_media: true # 历史图片替换为文字（识别过的保留描述），避免链接过期导致整轮请求失败
  silent_reply: true        # 非明确对机器人说话时，允许模型调用 no_reply 结束本轮
```

- 记忆按会话所有者隔离：私聊按用户，群聊按 `平台:频道ID`——也就是**同一个群共享一份记忆**。
- 对话会话也按相同规则归属：私聊按用户隔离，群聊同一频道共享会话、模型设置和历史；同一所有者的对话会串行处理。插件不会额外把群聊中的旁观消息缓存在内存并自动注入上下文；需要查询频道消息时可启用下方的聊天记录功能。
- `auto` 模式每轮会多一次后台 LLM 调用用于抽取记忆；群聊消息多时建议给 `memory.model` 配一个便宜的小模型。
- 记忆不会写入系统提示词，而是在每轮请求中作为当前用户消息之后的临时上下文消息注入（不进入会话历史，也不会被自动记忆抽取再次当作对话内容）；`max_memories` 只限制注入条数，按 `updated_at` 排序后取最近更新（相同时间按 `memory_id` 稳定排序），数据库中的记忆不会被删除。这样记忆更新只会改变本轮尾部上下文，不会破坏系统提示、工具定义与历史前缀的 prompt cache。
- `agentic` 模式同样会把当前记忆快照放进上述临时上下文，并在系统提示中加入静态的 `update_user_memory` 使用说明；`auto` 模式继续每轮后台抽取记忆。
- 会话清理在启动时执行一次，之后每 6 小时检查一次；删除过期会话时同步清理当前会话指针和模型设置。
- `strip_history_media` 只处理历史消息；当前消息的图片仍会正常传给视觉模型。历史图片第一次被清理时会永久替换为文字，避免下一轮再次下载过期链接。如果模型之前通过视觉工具识别过这张图，会用 `[历史图片: 描述]` 代替占位文字（描述缓存在 `.entari/data/entari_plugin_llm/image_descriptions.json`，最多保留 500 条）。
- `silent_reply` 只对“没有被 @ / 没有回复机器人”的触发生效（例如按概率插话）；明确叫到机器人时仍然必须回复。

### 聊天记录与历史查询

聊天记录与 Agno 对话历史、长期记忆是分开的功能，默认关闭。启用后会把收到的消息、机器人发出的消息及撤回状态写入 `entari-plugin-database` 使用的数据库；记录按机器人账号、平台、适配器和频道隔离。

```yaml
entari_plugin_llm:
  chatlog_enabled: true
  # 可选：手动配置工具并调整调用次数
  tools:
    ::chat_history:
      $call_limit: 3
      $allowed_callers: [direct, programmatic]
```

开启 `chatlog_enabled` 后，如果没有显式配置 `::chat_history`，插件会自动加载该工具，并默认限制每轮最多调用 3 次。它只查询当前会话所在频道的记录，支持以下用法：

下面的 `tools.chat_history(...)` 示例用于已启用 PTC、且 `chat_history` 已获 `programmatic` 授权的沙箱代码；普通 Tool Call 仍由模型直接调用该工具。

```python
await tools.chat_history(minutes=10, limit=20)  # 最近 10 分钟
await tools.chat_history(limit=20)               # 最近 20 条
await tools.chat_history(message_id=123)         # 按记录中的本地 ID 查询该消息及前后文
await tools.chat_history(quote=True)             # 查询当前消息所引用的记录及前后文
```

查询结果包含本地消息 ID（如 `#123`），后续可用 `message_id` 定位；引用查询依赖引用消息已被记录。撤回消息会保留撤回标记，但常规历史查询不会返回其正文。聊天记录功能不会自动回填启用前的消息。

### 扩展接口

其他插件可以订阅对话流程事件来追加提示词或改写回复：

```python
from arclet.entari import plugin
from entari_plugin_llm import LLMCollectVariableEvent, LLMResponseEvent

collect = plugin.dispatch(LLMCollectVariableEvent)
response = plugin.dispatch(LLMResponseEvent)


@collect.on()
async def add_instruction(event: LLMCollectVariableEvent):
    # 直接修改事件字段并返回 None 即可，返回 dict 仍会作为变量注入
    event.instructions.append("回答时优先使用短句。")


@response.on()
async def replace_reply(event: LLMResponseEvent):
    # 返回 MessageChain 替换回复，返回 False 阻止发送，返回 None 保持原样
    return event.message
```

- `LLMCollectVariableEvent` 提供 `session`、`llm_session`、`user_message`；`instructions` 以及事件返回的变量会作为动态上下文，合并进当前用户消息之后的临时消息（不进入会话历史，也不拼进系统提示词），以保持系统提示词稳定并提高 prompt cache 命中率。
- `LLMResponseEvent.message` 是即将发送的 `MessageChain`；该事件在普通对话与 `/llm ask` 两条路径上都会触发。
- `LLMToolEvent` 在工具调用时分发，包含目标工具、参数、会话和可用执行器；其他插件可以订阅它以观察或按事件返回值处理工具调用。
- Agno 运行期间的生命周期事件通过 `entari_plugin_llm.event.agent` 发布为 `AgentEvent`，携带原始 Agno 事件及可用的会话、模型配置上下文。大多数事件是通知；`reasoning_step` 和 `output_model_response_completed` 支持 waterfall，`pre_hook_started` 与 `tool_call_error` 使用 post 语义。
- 包顶层还导出了 `supports_vision`、`get_model_config`、`resolve_session_owner`、`SessionInfo`、`SessionLocks` 与 `owner_lock_key`，供外部插件判断视觉能力、读取模型配置或复用会话锁。

### 额外参数

`extra` 中的键如果与适配器的构造字段同名（如 `temperature`、`max_tokens`、`reasoning_effort`），会作为构造参数传入；其余键会合并进 `request_params`。运行时通过 `llm.generate(..., temperature=0.3)` 传入的参数优先级最高。

```yaml
models:
  - name: gpt-4o
    extra:
      temperature: 0.2
      max_tokens: 4096
      request_params:
        seed: 42
```

对于 GPT-5 / o 系列等不接受采样参数的模型，插件会自动忽略 `temperature`、`top_p`、`frequency_penalty`、`presence_penalty` 并输出一条警告。

Anthropic 原生适配器默认开启 `cache_system_prompt: true` 与 `cache_tools: true`（5 分钟缓存）；可以在 `extra` 中显式覆盖为 `false`，或设置 `extended_cache_time: true` 使用 1 小时缓存。还支持通过 `system_prompt_blocks` 追加独立的 system 块（元素可写 `text`、`cache`、`ttl: 5m | 1h`，插件会把 dict 转换为 Agno 的 `SystemPromptBlock`）：

```yaml
models:
  - name: claude-sonnet-4
    extra:
      system_prompt_blocks:
        - text: "以下是需要长期缓存的补充说明。"
          cache: true
          ttl: 5m
```

Anthropic 不允许在 `5m` 缓存块之后追加更长的 `1h` 缓存块（TTL 顺序需递增）；同时只有当缓存前缀达到 provider 的最小 token 数（Anthropic 通常约 1024 tokens）时才会实际命中缓存。

## 基本用法（示例）

作为插件使用时，包会在导入时通过 `metadata()` 注册插件信息，并在运行时加载配置、工具与服务。你可以在代码中直接引用导出的服务：

```python
from entari_plugin_llm import llm

# 在异步上下文中调用
resp = await llm.generate("Hello world")
```

### 工具与函数调用（Tool）

- 插件将符合 arclet.letoderea 订阅器规范的函数自动注册为可被 LLM 调用的工具。
- 工具的参数与文档由函数的 docstring 与类型注解自动生成 JSON Schema，以便 LLM 在函数调用时进行参数填充。
- 内置工具通过 `tools` 配置启用。例如 DeepSeek 搜索与网页抓取：

  ```yaml
  tools:
    ::deepseek_web:
      api_key: ${{ env.DEEPSEEK_API_KEY }}  # 单独配置，不会复用 models 中的 api_key
      count: 5                              # 搜索默认返回条数，1～50
      need_content: false                   # 搜索时是否默认附带网页正文
  ```

  启用后提供两个工具：`deepseek_search`（Query 搜索，支持 `site:`、`lang:`、`after:` 等语法）和
  `deepseek_fetch`（抓取单个链接并以 Markdown 返回正文）。两者均调用 `https://api.deepseek.com`
  的官方 Search / Fetch API，失败时会把错误信息作为工具结果返回给模型。

### 程序化工具调用（PTC）

PTC 允许模型把多个工具调用组织成一段 Python，在 Eryx WASM 沙箱中执行；中间结果可留在变量中，不必逐次放回模型上下文。沙箱通过 `tools` 与 `session` 异步 facade 访问宿主工具和当前会话，不直接执行在插件宿主的 Python 进程中。PTC 需要 Python >= 3.12 和上面的 `[ptc]` 可选依赖；插件其余功能仍可在 Python >= 3.11 下使用。

```yaml
entari_plugin_llm:
  ptc:
    code_execution_enabled: true
    prefer_programmatic_calling: true
    # 全局便捷白名单：增加 programmatic 权限，但不移除 direct 权限
    programmatic_tools:
      - chat_history
    # 以下副作用默认均关闭，按需单独启用
    session_send_enabled: false
    session_private_message_enabled: false
    allow_arbitrary_private_messages: false
    allow_admin_session_apis: false
    allow_command_execute: false

  tools:
    ::deepseek_web:
      api_key: ${{ env.DEEPSEEK_API_KEY }}
      $allowed_callers:
        # 仅允许在 PTC 沙箱中调用；不会作为普通模型工具暴露
        deepseek_search: [programmatic]
        # 两种调用方式都允许
        deepseek_fetch: [direct, programmatic]
```

启用 `code_execution_enabled` 后会自动加载控制工具 `ptc_execute` 和 `ptc_reset`，无需手动添加 `::ptc`。模型通过 `ptc_execute` 提交代码；代码支持顶层 `await`，用 `print(...)` 输出结果。例如：

```python
results = await tools.deepseek_search(query="Entari framework")
print(results)
print(await tools.help("tools.deepseek_search"))
print(await session.help("session.content"))
```

`tools` 中的名字沿用工具本身的名称；通过 `await tools.dir()` / `await tools.help(...)` 可查看当前可用工具，通过 `await session.dir()` / `await session.help(...)` 可查看当前会话 API。PTC 沙箱会按 LLM 会话保留变量；`ptc_reset` 会清除该沙箱中的变量、导入和状态。

工具调用权限由工具配置中的 `$allowed_callers` 控制，值可以是适用于该配置下所有工具的调用者列表，也可以是逐工具映射。调用者可设为 `direct`、`programmatic` 或两者；未配置时默认为 `direct`。也可在 Agno Toolkit 配置上使用相同规则，逐函数映射时使用 Toolkit 注册的函数名。`ptc.programmatic_tools` 是全局便捷白名单，只额外授予 `programmatic` 权限，不会取消 `direct` 权限；`prefer_programmatic_calling` 只调整 PTC 指令中的引导，不改变权限或可见性。

- 只有 `programmatic` 权限的工具会从普通模型工具列表隐藏，并仅可经 `tools.<工具名>` 调用；同时有 `direct` 与 `programmatic` 权限的工具仍可由两种方式调用。
- 若未启用 PTC，或 Python / Eryx 运行时不可用，`programmatic` 授权不会导致工具被隐藏：工具仍保留为普通模型工具，并会记录警告。
- `tools` 的工具调用和会话访问受每轮调用预算、执行超时、输出大小和沙箱内存等限制；相关限制可通过 `ptc.timeout`、`max_output_chars`、`max_result_bytes`、`max_memory_mb`、`max_host_calls`、`max_side_effect_calls` 等配置调整。
- 会话读取 API 默认可用；发送、私信、管理操作和命令执行分别由 `session_send_enabled`、`session_private_message_enabled`、`allow_admin_session_apis`、`allow_command_execute` 控制，默认关闭。私信默认只允许发给当前请求者；允许任意收件人还需显式开启 `allow_arbitrary_private_messages`。当前私聊中的请求者回复经共享回复事件处理；群聊上下文中的私信按 Entari 私信 API 发送。
- 开启当前会话发送能力后，发送、编辑和 reaction 操作仍经过 `LLMResponseEvent`，可被其他插件拦截或替换；该事件的 `source` 为 `"ptc"`，普通 LLM 回复则为 `"llm"`。

### 配置与热重载

插件使用 `Config` 对象管理模型、提示词、上下文长度以及工具调用的最大循环步数。修改 Entari 插件配置并触发 `ConfigReload` 事件可以热重载这些设置。

### Token 与费用统计

插件直接读取 Agno 原生 `RunOutput.metrics`：

- `total_tokens`：全局与会话统计保持一致，不依赖 LiteLLM 的 callback。
- `cost`：优先使用 provider 返回的费用（例如 OpenRouter、部分 OpenAI 兼容端点）。如果 provider 没有返回，且安装了 `pricing` 可选依赖，则通过 `genai-prices` 根据模型名与 input/output/cache token 数估算。
- 未知模型、`genai-prices` 未安装或价格数据不匹配时，费用显示为“未统计”，不会影响正常对话。
- 费用以 USD 显示（provider 返回值或 `genai-prices` 估算）；`genai-prices` 使用的是其内置价格快照，实际账单请以 provider 为准。

## 项目结构（重要文件与目录）

- `src/entari_plugin_llm/` - 插件实现代码
  - `__init__.py` - 插件元信息与自动注册
  - `config.py` - 模型与插件配置
  - `model_factory.py` - provider → Agno 原生适配器工厂，含 LiteLLM 兜底
  - `capabilities.py` - 视觉能力推断
  - `pricing.py` - provider cost 读取与 `genai-prices` 可选费用估算
  - `skills.py` - Agno Skills 的解析、加载与 `auto` / `always` 模式
  - `_litellm.py` - LiteLLM 可选依赖的懒加载入口
  - `skills/` - 内置技能目录（如 `skills/xml-output/SKILL.md`）
  - `service.py` - LLM 服务实现（Agent 调用、工具调用处理、vision、token/费用统计等）
  - `ptc/` - PTC 沙箱、持久运行时、工具与会话桥接
  - `builtins/tools/ptc.py` - `ptc_execute` / `ptc_reset` 控制工具
  - `handlers/` - Entari 事件处理器（chat、command、check 等）
  - `tools/` - 插件提供的工具注册逻辑与内置工具（如 image_vision、webpage_processor）
- `main.py` - 一个简单的启动示例
- `pyproject.toml` - 项目与依赖配置

## 开发与调试

在开发过程中你可以编辑 `entari.yml` 或插件配置，并使用 Entari 的配置热重载来应用更改。

运行单元测试：

```bash
python -m unittest discover -s tests -v
```

## 贡献

欢迎提交 issue 与 PR。请遵循仓库的编码风格与测试规范，尽量在 PR 中包含说明与复现步骤。

## 许可证

本项目遵循 MIT 许可证（见 `pyproject.toml` 中的 license 字段）。

## 联系方式

作者: RF-Tar-Railt, KomoriDev（详见 `src/entari_plugin_llm/__init__.py` 中的作者信息）

## 更多信息

请参阅 `pyproject.toml` 中的依赖与可选依赖（如浏览器、各 provider SDK、`genai-prices` 费用估算、LiteLLM 兜底等）以获取额外功能支持。
