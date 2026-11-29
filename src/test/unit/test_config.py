import pytest

from core.config import PROJECT_ROOT, ConfigError, load_settings

KEY = "sk-ant-test-key"


def write_env(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_values_from_env_file(tmp_path):
    env = write_env(
        tmp_path,
        f"ANTHROPIC_API_KEY={KEY}\nWHISPER_MODEL=small\nCLAUDE_MODEL=claude-opus-5-5\n",
    )
    settings = load_settings(env_path=env, environ={})
    assert settings.anthropic_api_key.get_secret_value() == KEY
    assert settings.whisper_model == "small"
    assert settings.claude_model == "claude-opus-5-5"


def test_defaults_when_optional_values_blank(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nWHISPER_MODEL=\nOUTPUT_DIR=\n")
    settings = load_settings(env_path=env, environ={})
    assert settings.whisper_model == "medium"
    assert settings.claude_model == "claude-sonnet-5-5"
    assert settings.output_dir == PROJECT_ROOT / "output"


def test_environment_overrides_env_file(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nWHISPER_MODEL=small\n")
    settings = load_settings(env_path=env, environ={"WHISPER_MODEL": "base"})
    assert settings.whisper_model == "base"


def test_missing_key_raises_clear_error(tmp_path):
    env = write_env(tmp_path, "ANTHROPIC_API_KEY=\n")
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is not set"):
        load_settings(env_path=env, environ={})


def test_missing_env_file_raises_when_key_required(tmp_path):
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        load_settings(env_path=tmp_path / "nope.env", environ={})


def test_key_not_required_for_download_and_transcribe_steps(tmp_path):
    settings = load_settings(env_path=tmp_path / "nope.env", environ={}, require_api_key=False)
    assert settings.anthropic_api_key.get_secret_value() == ""


def test_invalid_whisper_model_names_the_setting(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nWHISPER_MODEL=huge\n")
    with pytest.raises(ConfigError, match="WHISPER_MODEL"):
        load_settings(env_path=env, environ={})


def test_relative_output_dir_resolves_under_project_root(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nOUTPUT_DIR=out/custom\n")
    settings = load_settings(env_path=env, environ={})
    assert settings.output_dir == PROJECT_ROOT / "out" / "custom"


def test_absolute_output_dir_is_kept(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nOUTPUT_DIR={tmp_path}\n")
    settings = load_settings(env_path=env, environ={})
    assert settings.output_dir == tmp_path


def test_api_key_is_hidden_in_repr(tmp_path):
    env = write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\n")
    settings = load_settings(env_path=env, environ={})
    assert KEY not in repr(settings)
    assert KEY not in str(settings)


def test_fmp_key_is_optional_and_hidden(tmp_path):
    without = load_settings(env_path=write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\n"), environ={})
    assert without.fmp_api_key.get_secret_value() == ""  # US stocks simply stay unsupported
    with_key = load_settings(env_path=write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nFMP_API_KEY=fmp-secret\n"), environ={})
    assert with_key.fmp_api_key.get_secret_value() == "fmp-secret"
    assert "fmp-secret" not in repr(with_key)


def test_finmind_token_is_optional_and_kept_secret(tmp_path):
    without = load_settings(env_path=write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\n"), environ={})
    assert without.finmind_api_token.get_secret_value() == ""  # Taiwan data then comes from the exchange alone
    with_token = load_settings(env_path=write_env(tmp_path, f"ANTHROPIC_API_KEY={KEY}\nFINMIND_API_TOKEN=fm-secret\n"), environ={})
    assert with_token.finmind_api_token.get_secret_value() == "fm-secret"
    assert "fm-secret" not in repr(with_token)
