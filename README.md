# TimoCode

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
