"""Application settings, loaded from .env and process environment variables."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

WhisperModel = Literal["tiny", "base", "small", "medium", "large-v3"]


class ConfigError(Exception):
    """Raised when settings are missing or invalid."""


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    anthropic_api_key: SecretStr = SecretStr("")
    claude_model: str = Field(default="claude-sonnet-5-5", min_length=1)
    fmp_api_key: SecretStr = SecretStr("")  # optional: without it US stocks stay unsupported
    finmind_api_token: SecretStr = SecretStr("")  # optional: without it Taiwan data comes from the exchange alone
    whisper_model: WhisperModel = "medium"
    output_dir: Path = PROJECT_ROOT / "output"


def load_settings(
    env_path: Path | None = DEFAULT_ENV_PATH,
    environ: Mapping[str, str] | None = None,
    require_api_key: bool = True,
) -> Settings:
    """Build Settings from an env file, overridden by real environment variables.

    Pass ``environ`` to replace ``os.environ`` (used by tests).
    Set ``require_api_key=False`` for steps that never call Claude (download, transcribe).
    """
    values: dict[str, str] = {}
    if env_path is not None and env_path.exists():
        values.update({k: v for k, v in dotenv_values(env_path).items() if v is not None})
    values.update(os.environ if environ is None else environ)

    raw = {
        "anthropic_api_key": values.get("ANTHROPIC_API_KEY", "").strip(),
        "claude_model": values.get("CLAUDE_MODEL", "").strip(),
        "fmp_api_key": values.get("FMP_API_KEY", "").strip(),
        "finmind_api_token": values.get("FINMIND_API_TOKEN", "").strip(),
        "whisper_model": values.get("WHISPER_MODEL", "").strip(),
        "output_dir": values.get("OUTPUT_DIR", "").strip(),
    }
    # Blank values fall back to the defaults declared on Settings.
    kwargs = {name: value for name, value in raw.items() if value}

    if "output_dir" in kwargs:
        path = Path(kwargs["output_dir"]).expanduser()
        kwargs["output_dir"] = path if path.is_absolute() else PROJECT_ROOT / path

    try:
        settings = Settings(**kwargs)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']).upper()}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"Invalid settings in .env: {problems}") from exc

    if require_api_key and not settings.anthropic_api_key.get_secret_value():
        raise ConfigError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
    return settings
