"""Prompt files with YAML front-matter (`id`, `version`, ...). Prompts are files, never inline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import yaml

from app.config import PROMPTS_DIR


@dataclass(frozen=True)
class Prompt:
    id: str
    version: str
    meta: dict[str, object]
    body: str

    def render(self, **variables: object) -> str:
        """Replace `{name}` placeholders for the given names only (other braces are literal)."""

        def sub(m: re.Match[str]) -> str:
            key = m.group(1)
            return str(variables[key]) if key in variables else m.group(0)

        return re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", sub, self.body)


@cache
def load_prompt(prompt_id: str) -> Prompt:
    text = (PROMPTS_DIR / f"{prompt_id}.md").read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    if not m:
        raise ValueError(f"prompt {prompt_id} has no front-matter")
    meta = yaml.safe_load(m.group(1)) or {}
    return Prompt(
        id=str(meta.get("id", prompt_id)),
        version=str(meta.get("version", "0")),
        meta=meta,
        body=m.group(2).strip(),
    )


def prompt_versions(
    ids: tuple[str, ...] = (
        "verbalizer",
        "tutor_hint",
        "reply_classify",
        "polarity_crop",
        "value_crop",
        "switch_crop",
        "baseline_single_vlm",
        "baseline_netlist_vlm",
    ),
) -> dict[str, str]:
    out = {}
    for pid in ids:
        try:
            out[f"prompt/{pid}"] = load_prompt(pid).version
        except (OSError, ValueError):
            continue
    return out
