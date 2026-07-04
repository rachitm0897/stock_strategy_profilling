from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    values: dict[str, Any]

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.values
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, key: str) -> Path:
        raw = self.get("paths", key)
        if raw is None:
            raise KeyError(f"Unknown path setting: {key}")
        return (self.root / raw).resolve()


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "config" / "config.yaml").exists():
            return candidate
    raise FileNotFoundError("Could not find config/config.yaml. Run from the project folder.")


def load_config(root: Path | None = None) -> ProjectConfig:
    project_root = root or find_project_root()
    load_dotenv(project_root / ".env")
    with (project_root / "config" / "config.yaml").open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle)

    env_model = os.getenv("OPENAI_MODEL")
    if env_model:
        values.setdefault("strategy_discovery", {})["model"] = env_model

    return ProjectConfig(root=project_root, values=values)


def ensure_project_directories(config: ProjectConfig) -> None:
    for key in ("raw_data", "processed_data", "cache", "outputs"):
        config.path(key).mkdir(parents=True, exist_ok=True)
    outputs = config.path("outputs")
    for name in (
        "strategy_json",
        "equity_curves",
        "trades",
        "logs",
        "discovery_pending",
        "discovery_approved",
        "runs",
        "excel",
        "combined",
    ):
        (outputs / name).mkdir(parents=True, exist_ok=True)
    for name in ("existing", "strategies", "candidates", "approved", "rejected"):
        (config.root / "catalogue" / name).mkdir(parents=True, exist_ok=True)
    (config.root / "logs").mkdir(parents=True, exist_ok=True)
