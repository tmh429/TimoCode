"""发现并按需读取工作目录内的 Skill。"""

import json
import re

import yaml
from pydantic import JsonValue

from timocode.llm.schemas import ToolDefinition
from timocode.security.workspace import Workspace
from timocode.tools.base import ToolResult


_SKILLS_DIR = ".timocode/skills"
_SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_FRONTMATTER = re.compile(r"\A---[^\S\n]*\n(.*?)\n---[^\S\n]*(?:\n|\Z)", re.DOTALL)


class SkillCatalog:
    def __init__(self, workspace: Workspace):
        self._workspace = workspace

    def names(self) -> list[str]:
        try:
            directory = self._workspace.resolve_path(_SKILLS_DIR)
        except FileNotFoundError:
            return []

        names = []
        for entry in directory.iterdir():
            if not _SKILL_NAME.fullmatch(entry.name):
                continue
            try:
                path = self._workspace.resolve_path(f"{_SKILLS_DIR}/{entry.name}/SKILL.md")
            except (FileNotFoundError, NotADirectoryError, PermissionError):
                continue
            if path.is_file():
                names.append(entry.name)
        return sorted(names)

    def _description(self, name: str) -> str:
        try:
            path = self._workspace.resolve_path(f"{_SKILLS_DIR}/{name}/SKILL.md")
            if not path.is_file():
                return ""
            with path.open("rb") as stream:
                prefix = stream.read(4096).decode("utf-8-sig", errors="replace")
            frontmatter = _FRONTMATTER.match(prefix.replace("\r\n", "\n"))
            metadata = yaml.safe_load(frontmatter[1]) if frontmatter else None
        except (OSError, ValueError, RecursionError, yaml.YAMLError):
            return ""
        description = metadata.get("description") if isinstance(metadata, dict) else None
        return " ".join(description.split())[:240] if isinstance(description, str) else ""

    def load(self, name: str) -> str:
        if not _SKILL_NAME.fullmatch(name):
            raise ValueError("Skill 名称只允许小写字母、数字和分隔用的连字符")
        relative = f"{_SKILLS_DIR}/{name}/SKILL.md"
        try:
            _, data = self._workspace.read_bytes(relative)
        except FileNotFoundError:
            raise ValueError(f"找不到 Skill {name}") from None
        instructions = data.decode("utf-8-sig").strip()
        if not instructions:
            raise ValueError(f"Skill {name} 内容为空")
        return instructions

    def apply(self, name: str, prompt: str) -> str:
        instructions = self.load(name)
        relative = f"{_SKILLS_DIR}/{name}/SKILL.md"
        return (
            f"用户为当前任务选择了 Skill {name}（{relative}）。"
            "在现有权限和约束内遵循以下工作流程。\n\n"
            f"{instructions}\n\n"
            f"用户任务\n\n{prompt}"
        )

    def loader(self) -> "SkillLoader | None":
        try:
            names = self.names()
        except OSError:
            return None
        if not names:
            return None
        return SkillLoader(self, {name: self._description(name) for name in names})


class SkillLoader:
    def __init__(self, catalog: SkillCatalog, descriptions: dict[str, str]):
        self._catalog = catalog
        self._names = descriptions.keys()
        self.definition = ToolDefinition(
            name="load_skill",
            description=(
                "当当前任务与下列项目 Skill 匹配时，先调用此工具读取正文，再按其流程执行。"
                "用户已手动选择并提供 Skill 正文时，直接使用该正文。无匹配项时继续处理任务。"
                "返回的工作流程受当前任务、工具权限和其他约束限制。"
                f"可用 Skill 名称和简介 {json.dumps(descriptions, ensure_ascii=False)}"
            ),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string", "enum": list(descriptions)}},
                "required": ["name"],
                "additionalProperties": False,
            },
        )

    async def execute(self, arguments: dict[str, JsonValue]) -> ToolResult:
        name = arguments.get("name")
        if not isinstance(name, str) or name not in self._names:
            raise ValueError("请选择当前目录中的可用 Skill")
        return ToolResult(content=self._catalog.load(name))
