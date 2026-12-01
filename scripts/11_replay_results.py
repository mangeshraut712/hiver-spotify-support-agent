#!/usr/bin/env python3
"""Recompute archived metrics offline. Does not run an LLM or establish human gold."""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from eval.harness import accuracy, binary_prf, macro_f1

from spotify_agent.intents import INTENTS


def main() -> None:
    for system in ("trivial", "simple", "agent"):
        archived = json.loads((ROOT / f"results/metrics_{system}.json").read_text())
        rows = archived["examples"]
        truth = [r["gold_intent"] for r in rows]
        pred = [r["pred_intent"] for r in rows]
        result = {
            "n": len(rows),
            "intent_accuracy": accuracy(truth, pred),
            "intent_macro_f1": macro_f1(truth, pred, INTENTS),
            "escalate": binary_prf(
                [r["gold_escalate"] for r in rows],
                [r["pred_decision"] == "escalate" for r in rows],
            ),
        }
        if type(archived["n"]) is not int or archived["n"] != result["n"]:
            raise ValueError(f"Archived {system} n does not match predictions")
        metrics = [
            (key, result[key], archived[key])
            for key in ("intent_accuracy", "intent_macro_f1")
        ]
        metrics.extend(
            (f"escalate.{key}", value, archived["escalate"][key])
            for key, value in result["escalate"].items()
        )
        for key, expected, saved in metrics:
            if type(saved) not in (int, float) or not math.isclose(
                expected, saved, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(f"Archived {system} {key} does not match predictions")
        print(json.dumps({"system": system, "evidence": "archived_weak_labels_not_human_gold", **result}))


if __name__ == "__main__":
    main()
