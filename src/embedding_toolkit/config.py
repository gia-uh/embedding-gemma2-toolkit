"""`embedding_toolkit.config` — toolkit home and ``config.json``.

Configuration lives in ``<home>/config.json`` (default
``~/.local/share/embedding-toolkit/``), created on first use with the defaults
already visible. There are **no environment variables**; pass ``home=`` /
``--home`` for non-default installations such as tests.

The model cache is ``<home>/models/`` and every variant lives in its own
``<model-id>@<variant>/`` directory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .threads import AUTO_THREADS, parse_threads

#: Default toolkit home (no environment variables).
DEFAULT_HOME = Path.home() / ".local/share/embedding-toolkit"

CONFIG_NAME = "config.json"


@dataclass
class Config:
    """Toolkit configuration: cache location, current model/variant and runtime knobs."""

    home: Path
    cache_dir: Path
    current: str | None = None
    current_variant: str | None = None
    device: str = "cpu"
    threads: int | str = AUTO_THREADS


def load_config(home: str | Path | None = None) -> Config:
    """Load ``<home>/config.json``, creating it with defaults on first use."""
    home_path = Path(home).expanduser() if home is not None else DEFAULT_HOME
    home_path = home_path.resolve()
    config_path = home_path / CONFIG_NAME

    if not config_path.is_file():
        home_path.mkdir(parents=True, exist_ok=True)
        config = Config(home=home_path, cache_dir=home_path / "models")
        save_config(config)
        return config

    data = json.loads(config_path.read_text(encoding="utf-8"))
    cache_dir = Path(data.get("cache_dir") or (home_path / "models")).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = (home_path / cache_dir).resolve()
    raw_threads = data.get("threads", AUTO_THREADS)
    return Config(
        home=home_path,
        cache_dir=cache_dir,
        current=data.get("current"),
        current_variant=data.get("current_variant"),
        device=str(data.get("device", "cpu")),
        threads=parse_threads(
            AUTO_THREADS if raw_threads is None or raw_threads == "" else raw_threads
        ),
    )


def save_config(config: Config) -> None:
    """Persist a :class:`Config` atomically."""
    config.home.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "cache_dir": str(config.cache_dir),
        "current": config.current,
        "device": config.device,
        "threads": parse_threads(config.threads),
    }
    if config.current_variant is not None:
        payload["current_variant"] = config.current_variant
    target = config.home / CONFIG_NAME
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def update_config(home: str | Path | None = None, **changes: object) -> Config:
    """Load, patch and save the configuration in one call."""
    config = load_config(home)
    for key, value in changes.items():
        if not hasattr(config, key):
            raise AttributeError(f"unknown configuration key: {key}")
        setattr(config, key, value)
    save_config(config)
    return config


__all__ = [
    "CONFIG_NAME",
    "DEFAULT_HOME",
    "Config",
    "load_config",
    "save_config",
    "update_config",
]
