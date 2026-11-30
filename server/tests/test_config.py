import pytest

from erivator_server import __main__ as server_main
from erivator_server.config import Settings


def test_settings_from_environment(tmp_path):
    settings = Settings.from_env(
        {
            "ERIVATOR_DATA_DIR": str(tmp_path),
            "ERIVATOR_API_KEY": "  ",  # blank means unset
            "ERIVATOR_WORKERS": "2",
            "ERIVATOR_MAX_UPLOAD_MB": "1.5",
            "ERIVATOR_ENABLED_MODELS": "general-x4, anime-x4,",
        }
    )
    assert settings.data_dir == tmp_path and settings.api_key is None
    assert settings.workers == 2 and settings.max_upload_bytes == int(1.5 * 1024 * 1024)
    assert settings.enabled_models == ("general-x4", "anime-x4")


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "abc", "-1"])
def test_bad_numbers_are_refused_at_startup(value):
    with pytest.raises(ValueError, match="ERIVATOR_MAX_UPLOAD_MB"):
        Settings.from_env({"ERIVATOR_MAX_UPLOAD_MB": value})


def test_at_least_one_worker():
    with pytest.raises(ValueError, match="WORKERS"):
        Settings.from_env({"ERIVATOR_WORKERS": "0"})


def test_server_runs_in_one_process(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setenv("ERIVATOR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("WEB_CONCURRENCY", "4")  # must not turn into several processes
    monkeypatch.setattr(server_main.uvicorn, "run", lambda app, **kw: calls.update(kw))
    assert server_main.main() == 0
    assert calls["workers"] == 1 and calls["port"] == 8080
