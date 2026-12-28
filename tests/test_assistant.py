import json
import sqlite3
from contextlib import closing

import pytest

from voxtrust.assistant import ask, check_grounding, transport_from_environment
from voxtrust.evaluate import SCHEMA
from voxtrust.evidence import Evidence, QueryError


@pytest.fixture
def evidence(tmp_path):
    db_path, split = tmp_path / "results.sqlite", tmp_path / "split.csv"
    split.write_text("patient,vendor,split\nPAT1,C,test_other_vendor\nPAT2,C,test_other_vendor\n")
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute(SCHEMA)
        for patient, base in (("PAT1", 0.9), ("PAT2", 0.8)):
            for name, level, drop in (("clean", 0, 0), ("blur", 3, 0.1), ("motion", 3, 0.3)):
                for frame in (0, 1):
                    row = (
                        f"{patient}_sa.nii.gz", patient, frame, "t", name, level, 0, "m", "1", "rv",
                        base - drop, None, 0.5, 10.0, 11.0, -1.0, "",
                        "accept", "", "monai", "0", None,
                    )  # fmt: skip
                    db.execute(f"INSERT INTO results VALUES ({','.join('?' * len(row))})", row)
    return Evidence(db_path, split)


ARGS = {"metric": "dice", "structure": "rv", "set_name": "test_other_vendor"}


def test_numbers_are_computed_from_patients(evidence):
    clean = evidence.metric(**ARGS)
    assert (clean["mean"], clean["patients"]) == (0.85, 2)
    assert clean["ci95_low"] <= clean["mean"] <= clean["ci95_high"]
    assert clean["run_id"] == evidence.metric(**ARGS)["run_id"]
    change = evidence.change_from_clean(**ARGS, degradation="motion", level=3)
    assert change["mean"] == -0.3 and change["run_id"] != clean["run_id"]
    ranking = evidence.rank_degradations(**ARGS, level=3)["ranking"]
    assert [r["degradation"] for r in ranking] == ["motion", "blur"]
    assert "PAT" not in json.dumps([clean, change, ranking, evidence.describe()])


def test_missing_things_are_not_measured(evidence):
    with pytest.raises(QueryError, match="Not measured"):
        evidence.metric(**ARGS, degradation="ghosting", level=3)
    with pytest.raises(QueryError, match="Not measured"):
        evidence.metric(**{**ARGS, "metric": "hd95_mm"})


def scripted(*messages):
    """A stand-in for Groq that records what it was sent."""
    sent = []

    def send(body):
        sent.append(json.loads(json.dumps(body)))
        reply = messages[len(sent) - 1]
        return {"choices": [{"message": reply(sent) if callable(reply) else reply}]}

    return send, sent


def call(name, arguments):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"tool_calls": [{"id": "c1", "type": "function", "function": function}]}


def test_tool_loop_returns_grounded_answer(evidence):
    def reply(sent):
        result = json.loads(sent[-1]["messages"][-1]["content"])
        return {"content": f"RV Dice {result['mean']} over 2 patients [{result['run_id']}]."}

    send, sent = scripted(call("metric", ARGS), reply)
    answer = ask("How good is the RV?", evidence, send)
    assert answer.warnings == [] and "0.85" in answer.text
    assert sent[1]["messages"][-1]["role"] == "tool"
    assert "PAT" not in json.dumps(sent)


@pytest.mark.parametrize("name,arguments", [("metric", {"bad": 1}), ("os_system", {})])
def test_bad_calls_return_errors_to_the_model(evidence, name, arguments):
    send, _ = scripted(call(name, arguments), {"content": "Not measured."})
    assert "error" in ask("?", evidence, send).results[0]


def test_invented_numbers_and_ids_are_flagged():
    results = [{"run_id": "R-1a2b3c4d", "mean": -0.3, "patients": 2}]
    assert check_grounding("Change -0.3, 2 patients [R-1a2b3c4d]", "", results) == []
    warnings = check_grounding("Dice 0.97 [R-deadbeef]", "", results)
    assert len(warnings) == 2


def test_key_is_read_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        transport_from_environment(env_file)
    env_file.write_text('# note\nGROQ_API_KEY="abc"\n', encoding="utf-8-sig")
    assert transport_from_environment(env_file)
