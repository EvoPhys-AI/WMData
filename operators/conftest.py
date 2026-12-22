"""Make checkout operator packages available without installing inference tools."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
for source in sorted((ROOT / "operators").glob("*/src")):
    sys.path.insert(0, str(source))
sys.path.insert(0, str(ROOT / "integrations/reviewers/qc/src"))

import importlib.util
import pytest


@pytest.fixture
def quality_source(tmp_path):
    """Real H.264 + registered camera/hand fixture; never bypass Core validation."""
    spec = importlib.util.spec_from_file_location("quality_core_fixture", ROOT / "tests/test_validator.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    base = tmp_path / "source"
    fixture._build_dataset(base)
    return base, fixture
