# TimoCode

TimoCode 是一个用 Python 编写的终端编程 Agent。它使用支持工具调用的 OpenAI 兼容模型，在指定项目中搜索代码、编辑文件和运行测试，并把执行结果反馈给模型。你可以在终端连续交互，也可以直接传入一条任务。

## 快速开始

需要 Python 3.11 或更新版本，以及支持工具调用的模型服务。以下是 Windows PowerShell 示例：

```powershell
git clone https://github.com/tmh429/TimoCode.git
cd TimoCode
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
```

在 `.env` 中填写 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。如果在其他目录启动，可以用 `--env-file` 指定配置文件。

```powershell
# 进入交互模式
.\.venv\Scripts\timo.exe

# 执行单次任务
.\.venv\Scripts\timo.exe "查看项目入口，解释终端命令如何进入 Agent 循环"

# 操作另一个项目
.\.venv\Scripts\timo.exe --workspace "D:\projects\my-app" --env-file .env
```

在 macOS 或 Linux 上，可用 `cp .env.example .env` 复制配置，用 `.venv/bin/python` 安装，再用 `.venv/bin/timo` 启动。激活虚拟环境后可直接运行 `timo`。

## 日常使用

不指定 `--workspace` 时，工作目录默认为启动目录。内置工具支持列出文件、搜索文本、读取和修改文件，以及执行命令。文件修改和命令执行需要终端确认。

| 交互命令 | 用途 |
| --- | --- |
| `/status` | 查看当前会话、模型、工具和上下文状态 |
| `/new` | 新建会话 |
| `/resume <会话ID>` | 恢复已保存的会话 |
| `/model [名称]` | 查看或切换模型 |
| `/compact [保留回合数]` | 摘要压缩旧历史，默认保留最近两轮 |
| `/skill [名称]` | 查看项目 Skill，或为下一条任务指定 Skill |
| `/exit` | 退出 |

会话默认保存在工作目录的 `.timocode/sessions`，交互启动时会尝试恢复最近的兼容会话。可用 `--context-window` 配置上下文预算，用 `--trace` 保存结构化执行记录。运行 `timo --help` 查看完整参数。

### 在 Docker 中执行命令

准备可用的 Docker 引擎和本地 Linux Python 镜像后，可以把命令执行切换到容器。TimoCode 将工作目录快照以只读方式挂载，命令在容器的临时副本中运行。容器禁用网络，适合运行测试和检查。

```sh
docker pull python:3.12-slim
timo --docker-image python:3.12-slim
```

## 使用项目 Skill

将工作流程写入工作目录下的 `.timocode/skills/<name>/SKILL.md`，例如 `.timocode/skills/review/SKILL.md`。名称使用小写字母和数字，词之间可用连字符分隔。文件使用 UTF-8。

```markdown
---
description: 审查代码改动，检查边界条件和回归风险。
---

# 代码审查

先阅读本次改动和相关测试。检查边界条件与回归风险，按影响从高到低列出问题，并给出文件位置。
```

直接输入任务即可，例如“帮我审查这次改动”。每轮开始时，TimoCode 会更新可用 Skill 名称和简介。模型判断适用时，会调用 `load_skill` 读取对应正文。给 `SKILL.md` 添加上述 `description` 能帮助模型匹配，也可以手动指定 Skill。

- 在交互模式输入 `/skill` 列出可用技能。
- 输入 `/skill review`，随后输入任务。TimoCode 会把 Skill 正文随该条任务发送并保存到会话历史。
- 单次任务可以运行 `timo --skill review "检查这次改动"`。

## 连接 stdio MCP 服务

准备一份可信的 JSON 配置，例如 `mcp.json`。以下示例假定你已准备好自己的 `my_mcp_server.py`。

```json
{
  "mcpServers": {
    "local": {
      "command": "python",
      "args": ["my_mcp_server.py"]
    }
  }
}
```

在终端运行 `timo --mcp-config mcp.json`。服务进程以选定的工作目录启动，可通过可选的 `env` 对象传递环境变量。MCP 启动命令以 TimoCode 的用户权限执行。每次外部工具调用都需要终端确认，无终端时会拒绝调用。恢复使用 MCP 的会话时，启动参数需提供同一组工具。首次启用 MCP 会创建使用新工具集的会话。

## 编码任务评测

仓库在 `evaluations/tasks/` 提供带独立验证脚本的编码任务。评测支持单任务、批量执行和固定任务集的配置对比，汇总任务成功率、Token 用量和耗时。运行任务需要已配置的模型、Docker 和上节拉取的镜像。以下命令在仓库根目录、已激活的虚拟环境中执行。

```sh
python -m timocode.evaluation evaluations/tasks/ascii-slug/task.json
python -m timocode.evaluation --batch evaluations/tasks
```

安装 `pip install -e ".[eval]"` 后，可以运行 `python -m timocode.evaluation --experiment evaluations/experiments/tool-context.json` 复现仓库中的对比实验并生成报告。

## 代码结构

| 目录 | 职责 |
| --- | --- |
| [`src/timocode/agent/`](src/timocode/agent/) | Agent 循环、会话持久化、上下文预算与历史压缩 |
| [`src/timocode/llm/`](src/timocode/llm/) | 模型配置、API 适配、流式响应和重试 |
| [`src/timocode/tools/`](src/timocode/tools/) | 工具注册、参数校验、编码工具和 MCP 适配 |
| [`src/timocode/security/`](src/timocode/security/) | 工作目录边界、操作权限和执行限制 |
| [`src/timocode/evaluation/`](src/timocode/evaluation/) | 评测运行、指标汇总与报告 |
