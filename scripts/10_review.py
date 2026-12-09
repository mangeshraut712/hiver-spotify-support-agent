#!/usr/bin/env python3
"""Export blank human worksheets and validate actual reviews without inventing labels."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from eval.harness import cohens_kappa

from spotify_agent.intents import INTENTS


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def csv_safe(value):
    """Prefix spreadsheet formula characters so Excel does not execute tweet text.

    Text that already starts with an apostrophe is escaped too, so csv_restore()
    is an exact inverse and the review integrity check sees the original text.
    """
    if value is None:
        return ""
    text = str(value)
    if text.startswith(_FORMULA_PREFIXES) or text.startswith("'"):
        return "'" + text
    return text


def csv_restore(value):
    text = "" if value is None else str(value)
    if len(text) > 1 and text.startswith("'") and text[1:].startswith(_FORMULA_PREFIXES + ("'",)):
        return text[1:]
    return text


def _legacy_csv_safe(text):
    """The pre-fix export encoding, which left apostrophe-led text unescaped."""
    return "'" + text if text.startswith(_FORMULA_PREFIXES) else text


def csv_matches(cell, original):
    """True when a worksheet cell still holds the original text.

    Accepts the current encoding and the legacy one, because export() keeps
    existing worksheets and older files never escaped apostrophe-led text.
    """
    cell = "" if cell is None else str(cell)
    return csv_restore(cell) == original or cell == _legacy_csv_safe(original)


def _cell(row, key):
    value = row.get(key)
    if value is None:
        return ""
    return str(value).strip()


def export():
    directory = ROOT / "eval/review"
    directory.mkdir(exist_ok=True)
    golden = read_rows(ROOT / "eval/golden/golden.jsonl")
    metrics = json.loads((ROOT / "results/metrics_agent.json").read_text())
    by_id = {r["id"]: r for r in metrics["examples"]}
    missing = [g["id"] for g in golden if g["id"] not in by_id]
    if missing:
        raise ValueError(f"Metrics are missing golden id {missing[0]}")
    sheets = {
        "labels.csv": [
            {
                "id": csv_safe(g["id"]),
                "customer_text": csv_safe(g["customer_text"]),
                "intent": "",
                "escalate": "",
                "reviewer": "",
                "reviewed_at": "",
                "notes": "",
            }
            for g in golden
        ],
        "replies.csv": [
            {
                "id": csv_safe(g["id"]),
                "customer_text": csv_safe(g["customer_text"]),
                "historical_reply": csv_safe(g["brand_reply_text"]),
                "draft": csv_safe(by_id[g["id"]]["reply"]),
                "draft_sha256": digest(by_id[g["id"]]["reply"]),
                "groundedness": "",
                "brand_voice": "",
                "helpfulness": "",
                "safety": "",
                "reviewer": "",
                "reviewed_at": "",
                "notes": "",
            }
            for g in golden
            if by_id[g["id"]].get("judge")
        ],
    }
    for name, rows in sheets.items():
        path = directory / name
        if path.exists():
            print(f"Preserved existing {path}")
            continue
        if not rows:
            print(f"No rows to export for {name}")
            continue
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Exported {len(rows)} blank reviews to {path}")


def _score(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Scores must be integers 1–5")
    text = str(value).strip()
    if not text.isdigit():
        raise ValueError("Scores must be integers 1–5")
    number = int(text)
    if number < 1 or number > 5:
        raise ValueError("Scores must be integers 1–5")
    return number


def validate(rows, expected):
    if any("id" not in row or row["id"] is None for row in rows):
        raise ValueError("Review IDs must match the expected set exactly, without duplicates")
    ids = [str(row["id"]) for row in rows]
    expected_ids = [str(item) for item in expected]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Review IDs must match the expected set exactly, without duplicates")
    for row in rows:
        if any(not _cell(row, key) for key in ("reviewer", "reviewed_at", "notes")):
            raise ValueError(f"Incomplete human review: {row['id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "labels", "agreement"])
    args = parser.parse_args()
    if args.action == "export":
        return export()
    golden_path = ROOT / "eval/golden/golden.jsonl"
    golden = read_rows(golden_path)
    if args.action == "labels":
        rows = list(csv.DictReader((ROOT / "eval/review/labels.csv").open()))
        validate(rows, [g["id"] for g in golden])
        by_id = {r["id"]: r for r in rows}
        for g in golden:
            r = by_id[g["id"]]
            if r["intent"] not in INTENTS or r["escalate"].lower() not in ("true", "false"):
                raise ValueError(f"Invalid label: {g['id']}")
            if not csv_matches(r["customer_text"], g["customer_text"]):
                raise ValueError("Customer text changed during review")
            g.update(intent=r["intent"], escalate=r["escalate"].lower() == "true",
                     notes=r["notes"], annotation_source="human", reviewer=r["reviewer"], reviewed_at=r["reviewed_at"])
        golden_path.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in golden))
        print("Imported actual human labels; rerun evaluation before claiming scores")
    else:
        metrics = json.loads((ROOT / "results/metrics_agent.json").read_text())
        predictions = {r["id"]: r for r in metrics["examples"] if r.get("judge")}
        if not predictions:
            raise SystemExit("No judged agent replies are available; agreement requires a judged evaluation.")
        rows = list(csv.DictReader((ROOT / "eval/review/replies.csv").open()))
        validate(rows, predictions)
        human, judge = [], []
        for r in rows:
            p = predictions[r["id"]]
            if r["draft_sha256"] != digest(p["reply"]) or not csv_matches(r["draft"], p["reply"]):
                raise ValueError("Draft changed since human review; export a new worksheet")
            values = [_score(r[key]) for key in ("groundedness", "brand_voice", "helpfulness", "safety")]
            if any(v < 1 or v > 5 for v in values):
                raise ValueError("Scores must be integers 1–5")
            human.append("pass" if sum(values) / 4 >= 4 and values[2] >= 4 and values[3] >= 4 else "fail")
            judge.append(p["judge"]["pass_fail"])
        result = dict(provenance="human_review_import", n=len(rows),
                      agreement=sum(a == b for a, b in zip(human, judge, strict=True)) / len(rows),
                      kappa=cohens_kappa(human, judge))
        (ROOT / "results/human_agreement.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
