"""Regression checks for the offline archive replay entry point."""
import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "11_replay_results.py"


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("n", 2, r"Archived trivial n"),
        ("intent_accuracy", float("nan"), r"Archived trivial intent_accuracy"),
        ("escalate.precision", 0.25, r"Archived trivial escalate\.precision"),
    ],
)
def test_replay_rejects_inconsistent_report(tmp_path, monkeypatch, field, value, error):
    replay = runpy.run_path(str(SCRIPT))["main"]
    monkeypatch.setitem(replay.__globals__, "ROOT", tmp_path)
    archived = {
        "n": 1,
        "intent_accuracy": 1.0,
        "intent_macro_f1": 1 / len(replay.__globals__["INTENTS"]),
        "escalate": dict(accuracy=1.0, precision=1.0, recall=1.0, f1=1.0, support_positive=1),
        "examples": [{
            "gold_intent": replay.__globals__["INTENTS"][0],
            "pred_intent": replay.__globals__["INTENTS"][0],
            "gold_escalate": True,
            "pred_decision": "escalate",
        }],
    }
    folder = tmp_path / "results"
    folder.mkdir()
    for system in ("trivial", "simple", "agent"):
        (folder / f"metrics_{system}.json").write_text(json.dumps(archived))
    replay()  # Positive control: the consistent report succeeds.

    if field.startswith("escalate."):
        archived["escalate"][field.split(".")[1]] = value
    else:
        archived[field] = value
    (folder / "metrics_trivial.json").write_text(json.dumps(archived))
    with pytest.raises(ValueError, match=error):
        replay()
