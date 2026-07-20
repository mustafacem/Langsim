import os

from langsim.env import load_project_env


def test_env_loader_reads_only_unset_allowed_keys(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENROUTER_API_KEY='from-file'\n"
        "OPENROUTER_MODEL=free/model\n"
        "UNRELATED=not-loaded\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL", "from-process")

    load_project_env(env_file)

    assert os.environ["OPENROUTER_API_KEY"] == "from-file"
    assert os.environ["OPENROUTER_MODEL"] == "from-process"
    assert "UNRELATED" not in os.environ

