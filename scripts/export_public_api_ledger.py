"""Export public billing metadata from the read-only local cumulative ledger."""
import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from decimal import Decimal
from pathlib import Path

SCALE = Decimal(10**9)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity check failed")
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute("select * from requests order by rowid")]


def totals(rows):
    units = sum(row["course_units"] or 0 for row in rows)
    return {
        "records": len(rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "known_course_cost_rmb": str(Decimal(units) / SCALE),
        "complete_course_cost_rmb": None if any(
            row["status"] in ("unknown", "pending") for row in rows
        ) else str(Decimal(units) / SCALE),
        "actual_account_debit_rmb": None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source = root / "runs/a129_B_ledger_return/private/ledger.sqlite"
    before = digest(source.read_bytes())
    rows = read_rows(source)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate request IDs")
    public = []
    allowed = ("requested_model", "served_model", "input_tokens", "output_tokens",
               "reserved_at", "resolved_at", "original_usage_event_sha256",
               "identity_basis", "accepted_history_sha256")
    for index, row in enumerate(rows, 1):
        payload = json.loads(row["payload"])
        item = {
            "ordinal": index,
            "request_id": row["id"],
            "scope": row["scope"],
            "status": row["status"],
            "course_units": row["course_units"],
            "course_cost_rmb": None if row["course_units"] is None else str(
                Decimal(row["course_units"]) / SCALE),
            "actual_account_debit_rmb": None,
            "raw_row_sha256": digest(json.dumps(
                row, sort_keys=True, ensure_ascii=False,
                separators=(",", ":")).encode()),
        }
        for key in allowed:
            item[key] = payload.get(key)
        pricing = payload.get("pricing", {})
        item["input_rmb_per_million"] = pricing.get("input_rmb_per_million")
        item["output_rmb_per_million"] = pricing.get("output_rmb_per_million")
        public.append(item)

    snapshots = []
    for rel in ("runs/a23_real_local_history/ledger.sqlite",
                "runs/a130_accepted_history_v2/private/before.sqlite",
                "runs/semantic_joint/runs/sa5_authorized_history_16/before.sqlite",
                "runs/pr3_joint_1127/runs/handoff_to_b_20261127/ledger.sqlite"):
        path = root / rel
        old = read_rows(path)
        old_ids = {row["id"] for row in old}
        now_ids = {row["id"] for row in rows}
        if old_ids - now_ids:
            raise ValueError("A historical request is absent from the current ledger")
        if [row["id"] for row in old] != [row["id"] for row in rows[:len(old)]]:
            raise ValueError("Snapshot order does not match the cumulative ledger")
        snapshots.append({"path": rel, "sha256": digest(path.read_bytes()),
                          "records": len(old), "all_ids_in_current": True,
                          "new_ids_since_snapshot": len(now_ids - old_ids)})
    if totals(rows[:437])["known_course_cost_rmb"] != "7.678695":
        raise ValueError("A151 checkpoint does not match its published summary")
    summary = {
        "snapshot_date": "2026-11-29",
        "source_path": source.relative_to(root).as_posix(),
        "source_sha256": before,
        "unit_rmb": "0.000000001",
        "raw_row_hash_definition": "SHA256 of request row dict, JSON sort_keys=True, ensure_ascii=False, separators=(',', ':')",
        "cumulative": totals(rows),
        "increments": [
            {"baseline_records": n, **totals(rows[n:])}
            for n in (335, 357, 437)
        ],
        "a151_scope_records": totals([r for r in rows if r["scope"].startswith("a151_")]),
        "historical_snapshots": snapshots,
        "scope_summary": [
            {"scope": scope, **totals([r for r in rows if r["scope"] == scope])}
            for scope in sorted({r["scope"] for r in rows})
        ],
        "new_training": 0, "new_model_api_calls": 0,
        "team_coverage_complete": False,
    }
    gap_source = root / "runs/pr3_joint_1127/research/joint_feedback_1127/results.json"
    request = json.loads(gap_source.read_text(encoding="utf-8"))["request"]
    gap = {k: request[k] for k in ("scope", "request_id", "status",
           "raw_record_sha256", "course_cost_rmb", "input_tokens",
           "output_tokens", "requested_model")}
    gap["source_report"] = "research/joint_feedback_1127/results.json"
    gap["present_in_canonical"] = gap["request_id"] in {r["id"] for r in rows}
    summary["teammate_reported_gap"] = gap
    if digest(source.read_bytes()) != before:
        raise ValueError("Source ledger changed during export")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in public),
        encoding="utf-8")
    for filename, selected in (("requests.csv", public),
                               ("increment_since_b357.csv", public[357:])):
        flat = [{k: v for k, v in r.items()
                 if k not in ("input_rmb_per_million", "output_rmb_per_million")}
                for r in selected]
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(public[0])[:-2])
            writer.writeheader()
            writer.writerows(flat)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"cumulative": summary["cumulative"],
                      "increments": summary["increments"],
                      "a151_scopes": summary["a151_scope_records"],
                      "source_preserved": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
