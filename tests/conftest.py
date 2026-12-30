"""pytest 公共配置：确保任何目录下运行 pytest 都能 import src.xxx。"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config):
    """Keep import-time settings and LabelImg's expanduser("~") inside pytest."""
    home = TemporaryDirectory(prefix="campus-pytest-")
    config.add_cleanup(home.cleanup)
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    # Windows expanduser uses USERPROFILE; POSIX uses HOME. Never setdefault:
    # a developer may already have configured these paths for the real apps.
    for key in ("HOME", "USERPROFILE", "YOLO_CONFIG_DIR"):
        env.setenv(key, home.name)
    env.setenv("MPLCONFIGDIR", str(Path(home.name) / "matplotlib"))
    env.setenv("YOLO_OFFLINE", "true")
    env.setenv("QT_QPA_PLATFORM", "offscreen")
    env.setenv("PYTHONDONTWRITEBYTECODE", "1")


@pytest.fixture(autouse=True)
def _isolate_yolo_config_between_tests(monkeypatch):
    # The real campus launcher sets YOLO_CONFIG_DIR. Keep that side effect
    # in its own test, not in the next test or its checkpoint-load subprocess.
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(Path.home()))
