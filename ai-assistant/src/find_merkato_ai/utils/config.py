"""Configuration loader combining YAML configs and environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


def get_project_root() -> Path:
    """Return the root directory of the ``ai-assistant`` project."""
    env_root = os.getenv("FIND_MERKATO_AI_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def load_yaml_file(path: Path | str) -> Dict[str, Any]:
    """Load a YAML file into a dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed YAML mapping.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML content does not parse to a dictionary.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")

    import yaml

    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a mapping: {file_path}")

    return data


@dataclass(frozen=True)
class EnvSettings:
    """Environment-variable-backed runtime settings."""

    app_env: str = "development"
    log_level: str = "INFO"
    hf_token: Optional[str] = None
    hf_home: Optional[str] = None
    intent_model_path: Optional[str] = None
    asr_model_name: Optional[str] = None
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: Optional[str] = None

    @classmethod
    def from_env(cls) -> "EnvSettings":
        """Read settings from process environment variables."""
        port_raw = os.getenv("API_PORT", "8000")
        try:
            api_port = int(port_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid API_PORT value: {port_raw!r}") from exc

        return cls(
            app_env=os.getenv("APP_ENV", "development"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            hf_token=os.getenv("HF_TOKEN") or None,
            hf_home=os.getenv("HF_HOME") or None,
            intent_model_path=os.getenv("INTENT_MODEL_PATH") or None,
            asr_model_name=os.getenv("ASR_MODEL_NAME") or None,
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=api_port,
            api_key=os.getenv("API_KEY") or None,
        )


@dataclass
class ProjectConfig:
    """Unified configuration container for datasets, models, training, and env settings."""

    project_root: Path
    dataset: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    env: EnvSettings = field(default_factory=EnvSettings.from_env)

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        """Resolve a configured path relative to ``project_root`` if not absolute."""
        path = Path(relative_or_absolute)
        return path if path.is_absolute() else (self.project_root / path).resolve()


def load_config(
    config_dir: Optional[Path | str] = None,
    env_file: Optional[Path | str] = None,
) -> ProjectConfig:
    """Load all YAML configuration files and environment settings.

    Args:
        config_dir: Optional directory containing ``dataset_config.yaml``,
            ``model_config.yaml``, and ``training_config.yaml``.
        env_file: Optional ``.env`` file path to load before reading env vars.

    Returns:
        Populated ``ProjectConfig`` instance.
    """
    project_root = get_project_root()
    resolved_env_file = Path(env_file) if env_file else project_root / ".env"
    if resolved_env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=resolved_env_file, override=False)

    resolved_config_dir = Path(config_dir) if config_dir else project_root / "configs"
    dataset_cfg = load_yaml_file(resolved_config_dir / "dataset_config.yaml")
    model_cfg = load_yaml_file(resolved_config_dir / "model_config.yaml")
    training_cfg = load_yaml_file(resolved_config_dir / "training_config.yaml")

    return ProjectConfig(
        project_root=project_root,
        dataset=dataset_cfg,
        model=model_cfg,
        training=training_cfg,
        env=EnvSettings.from_env(),
    )
