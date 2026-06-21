"""Configuration management — load config.yaml with env-var substitution."""

import os
import re
import yaml
from pathlib import Path


def load_config(config_path: str | Path | None = None) -> dict:
    """
    Load YAML config file with ${VAR_NAME} environment variable substitution.

    Args:
        config_path: Path to config file. Defaults to ./config.yaml.

    Returns:
        Config dictionary.
    """
    if config_path is None:
        # Search upwards from package root or cwd
        candidates = [
            Path.cwd() / "config.yaml",
            Path(__file__).parent.parent / "config.yaml",
        ]
        for p in candidates:
            if p.exists():
                config_path = p
                break
        else:
            raise FileNotFoundError("config.yaml not found in current dir or project root")

    config_path = Path(config_path)
    raw = config_path.read_text(encoding="utf-8")

    # Replace ${VAR_NAME} with environment value (empty string if unset)
    def _sub_env(m: re.Match) -> str:
        return os.environ.get(m.group(1), "")

    resolved = re.sub(r"\$\{(\w+)\}", _sub_env, raw)
    return yaml.safe_load(resolved)
