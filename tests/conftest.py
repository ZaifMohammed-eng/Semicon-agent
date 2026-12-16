import pytest

from semicon_agent.config import load_config


@pytest.fixture
def cfg(tmp_path):
    return load_config(overrides={"workdir": str(tmp_path / "work"), "validation": {"require": []}})
