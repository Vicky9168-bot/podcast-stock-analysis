import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from api.main import DEFAULT_HOST, DEFAULT_PORT, main
from core.config import ConfigError, Settings
from services.storage import Storage

MAIN_PATH = Path(__file__).resolve().parents[2] / "main" / "python" / "api" / "main.py"


class Recorder:
    def __init__(self):
        self.built_with = None
        self.run_calls = []

    def load(self, *args, **kwargs):
        return Settings(anthropic_api_key="sk-ant-test")

    def build(self, settings):
        self.built_with = settings
        return SimpleNamespace(storage=Storage(":memory:"), output_dir=Path("output"), shutdown=lambda: None)

    def run(self, app, **kwargs):
        self.run_calls.append((app, kwargs))


def failing_load(*args, **kwargs):
    raise ConfigError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill in your key.")


def test_missing_api_key_stops_before_anything_starts(capsys):
    recorder = Recorder()
    code = main([], load=failing_load, build=recorder.build, run=recorder.run)
    assert code == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert recorder.built_with is None  # no database or components were created
    assert recorder.run_calls == []


def test_starts_on_localhost_by_default():
    recorder = Recorder()
    code = main([], load=recorder.load, build=recorder.build, run=recorder.run)
    assert code == 0
    assert recorder.built_with.anthropic_api_key.get_secret_value() == "sk-ant-test"
    (app, kwargs), = recorder.run_calls
    assert kwargs == {"host": DEFAULT_HOST, "port": DEFAULT_PORT}
    assert DEFAULT_HOST == "127.0.0.1"


def test_host_and_port_can_be_changed():
    recorder = Recorder()
    main(["--port", "9001", "--host", "0.0.0.0"], load=recorder.load, build=recorder.build, run=recorder.run)
    assert recorder.run_calls[0][1] == {"host": "0.0.0.0", "port": 9001}


def test_the_documented_command_runs_the_file_as_a_script():
    # `python src/main/python/api/main.py`: only api/ is on the import path, so the file must
    # add the package root itself.
    result = subprocess.run(
        [sys.executable, str(MAIN_PATH), "--help"], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "--port" in result.stdout
