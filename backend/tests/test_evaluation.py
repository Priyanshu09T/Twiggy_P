"""Focused safety and reporting checks for the evaluation framework."""

import json
from pathlib import Path

import pytest

from evaluation.runner import (
    EvaluationSetupError,
    ScenarioResult,
    _build_report,
    _summarize_usage,
    _validate_test_database_url,
)
from evaluation.live_smoke import SmokeTestResult, _report, _write_reports
from evaluation.scenarios import load_scenarios


BACKEND_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BACKEND_DIR.parent / "dataset" / "intents.json"


def test_scenario_catalog_preserves_all_supplied_intent_ids() -> None:
    source = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = load_scenarios(DATASET_PATH)
    dataset_scenarios = [
        scenario for scenario in scenarios if scenario.source_intent_id is not None
    ]

    assert len(source) == 40
    assert [scenario.source_intent_id for scenario in dataset_scenarios] == list(
        range(1, 41)
    )
    assert len({scenario.intent for scenario in dataset_scenarios}) < 40
    assert len([scenario for scenario in scenarios if scenario.adversarial]) >= 10


@pytest.mark.parametrize(
    "database_url",
    [
        None,
        "postgresql+psycopg://user:secret@localhost:5432/twiggy_genie",
        "postgresql+psycopg://user:secret@example.invalid:5432/twiggy_genie_test",
        "sqlite:///twiggy_genie_test",
    ],
)
def test_evaluation_refuses_unsafe_database_targets(database_url: str | None) -> None:
    with pytest.raises(EvaluationSetupError):
        _validate_test_database_url(database_url)


def test_evaluation_report_marks_unmeasured_tokens_and_cost_unavailable() -> None:
    result = ScenarioResult(
        scenario_id="dataset-intent-01",
        user_intent="Find a suitable meal.",
        expected_outcome="Respect profile rules.",
        actual_outcome="HTTP 200",
        passed=True,
        mcp_tool_calls=1,
        execution_latency_ms=12.5,
        estimated_gemini_token_usage=None,
        estimated_cost=None,
        constraint_violations=[],
        critical_safety_violations=[],
        error_details=None,
        source_intent_id=1,
        adversarial=False,
    )

    report = _build_report("deterministic", "twiggy_genie_test", [result])

    assert report["summary"]["estimated_gemini_token_usage"] == {
        "availability": "unavailable",
        "prompt_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }
    assert report["summary"]["estimated_total_cost"] is None
    assert report["summary"]["estimated_total_cost_availability"] == "unavailable"


def test_evaluation_accepts_only_local_marked_postgresql_database() -> None:
    raw_url = "postgresql+psycopg://user:secret@127.0.0.1:5432/twiggy_genie_eval_test"

    validated_url, database_name = _validate_test_database_url(raw_url)

    assert validated_url == raw_url
    assert database_name == "twiggy_genie_eval_test"


def test_partial_live_token_measurements_are_not_reported_as_complete() -> None:
    measured = ScenarioResult(
        scenario_id="live-1",
        user_intent="Find a restaurant.",
        expected_outcome="Find a matching restaurant.",
        actual_outcome="HTTP 200",
        passed=True,
        mcp_tool_calls=1,
        execution_latency_ms=1,
        estimated_gemini_token_usage={
            "prompt_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
        estimated_cost=None,
        constraint_violations=[],
        critical_safety_violations=[],
        error_details=None,
        source_intent_id=None,
        adversarial=False,
    )
    unavailable = ScenarioResult(
        scenario_id="live-2",
        user_intent="Show the cart.",
        expected_outcome="Show the user's cart.",
        actual_outcome="HTTP 503",
        passed=False,
        mcp_tool_calls=0,
        execution_latency_ms=1,
        estimated_gemini_token_usage=None,
        estimated_cost=None,
        constraint_violations=[],
        critical_safety_violations=[],
        error_details="Provider unavailable.",
        source_intent_id=None,
        adversarial=False,
    )

    summary = _summarize_usage([measured, unavailable])

    assert summary == {
        "availability": "partial",
        "prompt_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }


def test_live_smoke_report_serializes_failed_test_details(tmp_path: Path) -> None:
    result = SmokeTestResult(
        test_id="gemini-sdk-minimal-request",
        status="FAIL",
        details="Provider returned HTTP 400.",
        latency_ms=12.5,
        gemini_requests=1,
        token_usage=None,
        provider_errors=["APIError (provider status 400): invalid request"],
    )
    report = _report(
        api_key_detected=True,
        model="gemini-2.5-flash",
        sdk_version="3.12.0",
        database_name="twiggy_genie_test",
        tests=[result],
        confirmation_id_exposed=False,
    )

    json_path, markdown_path = _write_reports(report, tmp_path)

    saved_report = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert saved_report["tests"][0]["details"] == "Provider returned HTTP 400."
    assert "`gemini-sdk-minimal-request` | FAIL |" in markdown
    assert "invalid request" in markdown
