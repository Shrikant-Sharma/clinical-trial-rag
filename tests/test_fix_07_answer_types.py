import json
from unittest.mock import patch

from src import tools_agent


def test_answer_repair():
    data = {"nct_ids": [], "conditions": [], "not_found": False}
    for flag in ("unknown", [0], 1, None):
        assert tools_agent.parse_answer(json.dumps(dict(data, not_found=flag))) is None
    assert tools_agent.parse_answer('{"not_found": true}') is None
    with patch.object(tools_agent, "run_loop", side_effect=['{"not_found": 1}', json.dumps(data)]):
        result = tools_agent.solve(None, "test", None)
    assert result["answer"] == data and result["log"]["format_repairs"] == 1
