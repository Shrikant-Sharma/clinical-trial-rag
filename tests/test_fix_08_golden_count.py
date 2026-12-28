import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from unittest.mock import patch

import common
import gate
import yaml


def test_missing_run():
    cfg = yaml.safe_load((gate.EVAL / "gate.yaml").read_text())
    with patch.object(gate, "read_json_or_none", return_value=None):
        rows = gate.evaluate(cfg)
    assert any(g == "answers" and str(len(common.golden_set())) in msg for g, msg, _, _ in rows)
