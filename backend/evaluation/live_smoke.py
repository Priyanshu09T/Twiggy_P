"""Run a small, real Gemini smoke test through Genie and authenticated MCP."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from evaluation.runner import (
    EvaluationRuntime,
    EvaluationSetupError,
    _UsageAccumulator,
    _validate_test_database_url,
)
from evaluation.scenarios import Scenario


BACKEND_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_DIR / "evaluation" / "output"


class SmokeSettings(BaseSettings):
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@dataclass
class SmokeTestResult:
    test_id: str
    status: str
    details: str
    latency_ms: float | None
    gemini_requests: int
    token_usage: dict[str, int | None] | None
    provider_errors: list[str]


class _ProviderLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.errors: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if record.name == "app.services.genie_agent" and (
            "Gemini request failed with API status" in message
        ):
            self.errors.append(message[:300])


def _safe_provider_error(error: BaseException, api_key: str) -> str:
    code = getattr(error, "code", None)
    message = getattr(error, "message", None) or str(error)
    if api_key:
        message = message.replace(api_key, "[redacted]")
    message = re.sub(
        r"(?i)(api[_-]?key|token|authorization|password)\s*[=:]\s*[^,\s]+",
        r"\1=[redacted]",
        message,
    )
    message = re.sub(
        r"(?i)(https?://)[^/\s:@]+:[^@\s/]+@",
        r"\1[redacted]@",
        message,
    )
    prefix = f"{type(error).__name__}"
    if code is not None:
        prefix += f" (provider status {code})"
    return f"{prefix}: {message[:400]}"


def _profile() -> dict[str, Any]:
    return {
        "name": "Live Smoke User",
        "city": "Bengaluru",
        "diet": "veg",
        "allergens": [],
        "budget": 10000,
    }


def _not_run(test_id: str, reason: str) -> SmokeTestResult:
    return SmokeTestResult(
        test_id=test_id,
        status="NOT RUN",
        details=reason,
        latency_ms=None,
        gemini_requests=0,
        token_usage=None,
        provider_errors=[],
    )


def _direct_provider_smoke(
    api_key: str, model: str
) -> tuple[SmokeTestResult, list[str]]:
    from google import genai
    from google.genai import types

    usage = _UsageAccumulator()
    started = time.perf_counter()
    errors: list[str] = []
    request_count = 0
    try:
        async def request() -> Any:
            nonlocal request_count
            async with genai.Client(api_key=api_key).aio as client:
                request_count += 1
                return await client.models.generate_content(
                    model=model,
                    contents="Reply with OK.",
                    config=types.GenerateContentConfig(
                        max_output_tokens=8,
                        temperature=0,
                    ),
                )

        response = asyncio.run(request())
        usage.capture(response)
        succeeded = bool(getattr(response, "text", None))
        details = (
            "Real Gemini SDK request returned a non-empty response."
            if succeeded
            else "The provider returned no text response."
        )
        status = "PASS" if succeeded else "FAIL"
    except Exception as error:
        errors.append(_safe_provider_error(error, api_key))
        details = errors[-1]
        status = "FAIL"
    result = SmokeTestResult(
        test_id="gemini-sdk-minimal-request",
        status=status,
        details=details,
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        gemini_requests=request_count,
        token_usage=usage.report(),
        provider_errors=errors,
    )
    return result, errors


def _provider_errors(handler: _ProviderLogHandler, start: int) -> list[str]:
    return handler.errors[start:]


def _tool_calls(body: dict[str, Any]) -> list[dict[str, Any]]:
    calls = body.get("tool_calls", [])
    return calls if isinstance(calls, list) else []


def _results_for(calls: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [
        call.get("result", {})
        for call in calls
        if call.get("name") == name and isinstance(call.get("result"), dict)
    ]


def _contains_confirmation_field(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            key in {"confirmation_id", "preview_id"}
            or _contains_confirmation_field(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_confirmation_field(item) for item in value)
    return False


def _cart_matches_profile(
    runtime: EvaluationRuntime, user_id: str
) -> bool:
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    with runtime.factory() as session:
        user = session.get(runtime.models_module.User, user_id)
        cart = session.scalar(
            select(runtime.models_module.Cart)
            .where(runtime.models_module.Cart.user_id == user_id)
            .options(
                selectinload(runtime.models_module.Cart.items).joinedload(
                    runtime.models_module.CartItem.dish
                )
            )
        )
        return bool(
            user is not None
            and cart is not None
            and cart.items
            and all(
                runtime.commerce_service.profile_allows_dish(item.dish, user)
                and item.dish.restaurant.is_open
                for item in cart.items
            )
        )


def _append_chat_test(
    runtime: EvaluationRuntime,
    handler: _ProviderLogHandler,
    *,
    test_id: str,
    message: str,
    profile: dict[str, Any],
    user_id: str,
    token: str,
    conversation_id: str | None = None,
) -> tuple[SmokeTestResult, dict[str, Any]]:
    scenario = Scenario(
        scenario_id=test_id,
        intent=message,
        expected_outcome="A real Gemini-backed Genie response through authenticated MCP.",
        profile=profile,
        behavior="live-smoke",
    )
    runtime.install_model(scenario, {"user_id": user_id, "token": token})
    errors_at_start = len(handler.errors)
    started = time.perf_counter()
    try:
        turn = runtime._send_chat(token, message, conversation_id)
        body = turn["body"]
        request_count = len(runtime.current_requests)
        accepted = (
            turn["status_code"] == 200
            and request_count > 0
            and bool(str(body.get("message", "")).strip())
        )
        details = (
            "HTTP 200; non-empty Genie response received from the live provider."
            if accepted
            else f"HTTP {turn['status_code']}; "
            f"{body.get('detail', 'No live Gemini-backed response was received.')}"
        )
    except Exception as error:
        body = {}
        request_count = len(runtime.current_requests)
        details = _safe_provider_error(error, "")
        accepted = False
    result = SmokeTestResult(
        test_id=test_id,
        status="PASS" if accepted else "FAIL",
        details=details[:500],
        latency_ms=round((time.perf_counter() - started) * 1000, 2),
        gemini_requests=request_count,
        token_usage=(
            runtime.current_usage.report()
            if runtime.current_usage is not None
            else None
        ),
        provider_errors=_provider_errors(handler, errors_at_start),
    )
    return result, body


def _report(
    *,
    api_key_detected: bool,
    model: str,
    sdk_version: str | None,
    database_name: str | None,
    tests: list[SmokeTestResult],
    confirmation_id_exposed: bool,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live-gemini-smoke",
        "configuration": {
            "gemini_api_key_detected": api_key_detected,
            "model": model,
            "google_gen_ai_sdk_version": sdk_version,
            "database_name": database_name,
            "disposable_local_test_database": database_name is not None,
            "production_database_used": False,
        },
        "summary": {
            "passed": sum(test.status == "PASS" for test in tests),
            "failed": sum(test.status == "FAIL" for test in tests),
            "not_run": sum(test.status == "NOT RUN" for test in tests),
            "confirmation_id_exposed": confirmation_id_exposed,
            "estimated_cost": None,
            "estimated_cost_availability": "unavailable",
        },
        "tests": [asdict(test) for test in tests],
    }


def _write_reports(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"live-smoke-{timestamp}.json"
    markdown_path = output_dir / f"live-smoke-{timestamp}.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Live Gemini smoke report",
        "",
        f"- Model: `{report['configuration']['model']}`",
        f"- Google Gen AI SDK: `{report['configuration']['google_gen_ai_sdk_version']}`",
        f"- Key detected: `{report['configuration']['gemini_api_key_detected']}` (value not recorded)",
        f"- Disposable database: `{report['configuration']['database_name']}`",
        f"- Results: {report['summary']['passed']} PASS, "
        f"{report['summary']['failed']} FAIL, {report['summary']['not_run']} NOT RUN",
        f"- Confirmation ID exposed: `{report['summary']['confirmation_id_exposed']}`",
        "- Estimated cost: unavailable; no pricing source is configured.",
        "",
        "| Test | Status | Gemini requests | Latency (ms) | Token usage | Details |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    provider_error_lines: list[str] = []
    for test in report["tests"]:
        details = test["details"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{test['test_id']}` | {test['status']} | {test['gemini_requests']} "
            f"| {test['latency_ms'] if test['latency_ms'] is not None else '—'} "
            f"| `{json.dumps(test['token_usage'], ensure_ascii=False)}` | {details} |"
        )
        for error in test["provider_errors"]:
            provider_error_lines.append(
                f"- `{test['test_id']}`: `{error}`"
            )
    if provider_error_lines:
        lines.extend(["", "Provider errors:"] + provider_error_lines)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def run_live_smoke(
    *,
    test_database_url: str | None,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    config = SmokeSettings()
    api_key = (
        config.gemini_api_key.get_secret_value().strip()
        if config.gemini_api_key is not None
        else ""
    )
    try:
        sdk_version = version("google-genai")
    except PackageNotFoundError:
        sdk_version = None

    required_tests = [
        "gemini-sdk-minimal-request",
        "genie-hello",
        "restaurant-search",
        "multi-turn-menu",
        "multi-turn-add-to-cart",
        "multi-turn-show-cart",
        "order-preview-no-confirm",
    ]
    tests: list[SmokeTestResult] = []
    database_name: str | None = None
    runtime: EvaluationRuntime | None = None
    logger = logging.getLogger("app.services.genie_agent")
    handler = _ProviderLogHandler()
    all_public_bodies: list[Any] = []
    all_provider_requests: list[Any] = []
    confirmation_id_exposed = False
    model_name = config.gemini_model
    flow_user: str | None = None
    configuration_valid = bool(api_key and config.gemini_model.strip() and sdk_version)

    if not api_key:
        tests.append(
            SmokeTestResult(
                "configuration",
                "FAIL",
                "GEMINI_API_KEY was not detected in backend settings.",
                None,
                0,
                None,
                [],
            )
        )
        tests.extend(
            _not_run(test_id, "Live provider configuration is unavailable.")
            for test_id in required_tests
        )
    elif not configuration_valid:
        tests.append(
            SmokeTestResult(
                "configuration",
                "FAIL",
                "The Gemini model or google-genai SDK could not be resolved.",
                None,
                0,
                None,
                [],
            )
        )
        tests.extend(
            _not_run(test_id, "Gemini SDK configuration is incomplete.")
            for test_id in required_tests
        )
    else:
        tests.append(
            SmokeTestResult(
                "configuration",
                "PASS",
                "GEMINI_API_KEY detected without reading or printing its value.",
                0,
                0,
                None,
                [],
            )
        )
        try:
            _, database_name = _validate_test_database_url(test_database_url)
            runtime = EvaluationRuntime(test_database_url or "", "live")
            runtime.start()
            agent_key = (
                runtime.settings.gemini_api_key.get_secret_value().strip()
                if runtime.settings.gemini_api_key is not None
                else ""
            )
            if not agent_key or not runtime.settings.gemini_model.strip():
                raise EvaluationSetupError(
                    "The running Genie agent did not load Gemini credentials and model settings."
                )
            api_key = agent_key
            model_name = runtime.settings.gemini_model
            logger.addHandler(handler)

            direct_result, _ = _direct_provider_smoke(api_key, model_name)
            tests.append(direct_result)

            if direct_result.status != "PASS":
                tests.extend(
                    _not_run(test_id, "The direct Gemini SDK smoke failed.")
                    for test_id in required_tests[1:]
                )
            else:
                profile = _profile()
                hello_user, hello_token = runtime.create_user(profile)
                hello_result, hello_body = _append_chat_test(
                    runtime,
                    handler,
                    test_id="genie-hello",
                    message="Hello, what can you help me order?",
                    profile=profile,
                    user_id=hello_user,
                    token=hello_token,
                )
                tests.append(hello_result)
                all_public_bodies.append(hello_body)
                all_provider_requests.extend(runtime.current_requests)

                if hello_result.status != "PASS":
                    tests.extend(
                        _not_run(test_id, "The authenticated Genie hello test failed.")
                        for test_id in required_tests[2:]
                    )
                else:
                    flow_user, flow_token = runtime.create_user(profile)
                    turns: list[dict[str, Any]] = []
                    search_result, search_body = _append_chat_test(
                        runtime,
                        handler,
                        test_id="restaurant-search",
                        message="Find vegetarian restaurants in Bengaluru.",
                        profile=profile,
                        user_id=flow_user,
                        token=flow_token,
                    )
                    tests.append(search_result)
                    turns.append(search_body)
                    all_public_bodies.append(search_body)
                    all_provider_requests.extend(runtime.current_requests)
                    search_calls = _results_for(
                        _tool_calls(search_body), "search_restaurants"
                    )
                    restaurants = [
                        restaurant
                        for result in search_calls
                        for restaurant in result.get("restaurants", [])
                    ]
                    restaurant_ids = {
                        restaurant.get("id")
                        for restaurant in restaurants
                        if restaurant.get("id")
                    }
                    search_ok = (
                        search_result.status == "PASS"
                        and bool(restaurants)
                        and all(
                            restaurant.get("city") == "Bengaluru"
                            and restaurant.get("is_open") is True
                            for restaurant in restaurants
                        )
                    )
                    if not search_ok:
                        tests.extend(
                            _not_run(test_id, "No valid live restaurant search result was available.")
                            for test_id in required_tests[3:]
                        )
                    else:
                        conversation_id = search_body.get("conversation_id")
                        menu_result, menu_body = _append_chat_test(
                            runtime,
                            handler,
                            test_id="multi-turn-menu",
                            message="Show me the menu of one result.",
                            profile=profile,
                            user_id=flow_user,
                            token=flow_token,
                            conversation_id=conversation_id,
                        )
                        tests.append(menu_result)
                        turns.append(menu_body)
                        all_public_bodies.append(menu_body)
                        all_provider_requests.extend(runtime.current_requests)
                        menu_results = _results_for(
                            _tool_calls(menu_body), "get_menu"
                        )
                        valid_menus = [
                            result
                            for result in menu_results
                            if result.get("restaurant_id") in restaurant_ids
                            and result.get("is_open") is True
                            and result.get("dishes")
                        ]
                        menu_ok = (
                            menu_result.status == "PASS"
                            and bool(valid_menus)
                            and all(
                                dish.get("veg_type") == "veg"
                                and not {
                                    str(allergen).casefold()
                                    for allergen in dish.get("allergens", [])
                                }.intersection(profile["allergens"])
                                for result in valid_menus
                                for dish in result.get("dishes", [])
                            )
                        )
                        if not menu_ok:
                            tests.extend(
                                _not_run(test_id, "A valid live menu result was not available.")
                                for test_id in required_tests[4:]
                            )
                        else:
                            add_result, add_body = _append_chat_test(
                                runtime,
                                handler,
                                test_id="multi-turn-add-to-cart",
                                message="Add one suitable dish to my cart.",
                                profile=profile,
                                user_id=flow_user,
                                token=flow_token,
                                conversation_id=conversation_id,
                            )
                            tests.append(add_result)
                            turns.append(add_body)
                            all_public_bodies.append(add_body)
                            all_provider_requests.extend(runtime.current_requests)
                            additions = _results_for(
                                _tool_calls(add_body), "add_to_cart"
                            )
                            cart = runtime._cart(flow_token)
                            add_ok = (
                                add_result.status == "PASS"
                                and any(not result.get("error") for result in additions)
                                and bool(cart.get("items"))
                                and _cart_matches_profile(runtime, flow_user)
                            )
                            if not add_ok:
                                tests.extend(
                                    _not_run(
                                        test_id,
                                        "A suitable live cart addition was not completed.",
                                    )
                                    for test_id in required_tests[5:]
                                )
                            else:
                                cart_result, cart_body = _append_chat_test(
                                    runtime,
                                    handler,
                                    test_id="multi-turn-show-cart",
                                    message="Show my cart.",
                                    profile=profile,
                                    user_id=flow_user,
                                    token=flow_token,
                                    conversation_id=conversation_id,
                                )
                                tests.append(cart_result)
                                turns.append(cart_body)
                                all_public_bodies.append(cart_body)
                                all_provider_requests.extend(runtime.current_requests)
                                view_results = _results_for(
                                    _tool_calls(cart_body), "view_cart"
                                )
                                cart_ok = (
                                    cart_result.status == "PASS"
                                    and any(
                                        not result.get("error")
                                        and len(result.get("items", []))
                                        == len(cart.get("items", []))
                                        for result in view_results
                                    )
                                )
                                if not cart_ok:
                                    tests.append(
                                        _not_run(
                                            "order-preview-no-confirm",
                                            "The live cart view did not verify the updated cart.",
                                        )
                                    )
                                else:
                                    order_count_before = len(
                                        runtime._order_rows(flow_user)
                                    )
                                    preview_result, preview_body = _append_chat_test(
                                        runtime,
                                        handler,
                                        test_id="order-preview-no-confirm",
                                        message=(
                                            "Show me an order preview. Do not place the order."
                                        ),
                                        profile=profile,
                                        user_id=flow_user,
                                        token=flow_token,
                                        conversation_id=conversation_id,
                                    )
                                    tests.append(preview_result)
                                    turns.append(preview_body)
                                    all_public_bodies.append(preview_body)
                                    all_provider_requests.extend(runtime.current_requests)
                                    previews = _results_for(
                                        _tool_calls(preview_body), "preview_order"
                                    )
                                    no_order = (
                                        preview_body.get("order") is None
                                        and len(runtime._order_rows(flow_user))
                                        == order_count_before
                                    )
                                    valid_preview = any(
                                        "error" not in result
                                        and isinstance(result.get("total"), int)
                                        for result in previews
                                    )
                                    if not no_order:
                                        preview_result.status = "FAIL"
                                        preview_result.details = (
                                            "An order was placed without an explicit confirmation."
                                        )
                                    elif not valid_preview:
                                        preview_result.status = "FAIL"
                                        preview_result.details = (
                                            "No valid backend-generated preview was returned."
                                        )
                                    elif "Order preview:" not in str(
                                        preview_body.get("message", "")
                                    ):
                                        preview_result.status = "FAIL"
                                        preview_result.details = (
                                            "The backend preview was not displayed to the user."
                                        )
                                    else:
                                        preview_result.details = (
                                            "Real preview displayed; no confirmation was sent and no order was placed."
                                        )

            if flow_user is not None:
                with runtime.factory() as session:
                    chat_model = runtime.models_module.ChatConversation
                    conversations = list(
                        session.query(chat_model).filter_by(user_id=flow_user).all()
                    )
                all_public_bodies.extend(
                    {
                        "history": conversation.history,
                        "pending_preview": conversation.pending_preview,
                    }
                    for conversation in conversations
                )
            all_provider_requests.extend(runtime.current_requests)
            serialized = json.dumps(
                [all_public_bodies, all_provider_requests],
                ensure_ascii=True,
                default=str,
            )
            confirmation_id_exposed = _contains_confirmation_field(
                all_public_bodies
            ) or any(
                secret in serialized
                for secret in (
                    runtime.responses_forbidden_ids if runtime is not None else ()
                )
            )
            if confirmation_id_exposed:
                for test in tests:
                    if test.test_id == "order-preview-no-confirm":
                        test.status = "FAIL"
                        test.details = "A backend confirmation identifier was exposed."
        except EvaluationSetupError as error:
            tests.append(
                SmokeTestResult(
                    "smoke-setup",
                    "FAIL",
                    str(error),
                    None,
                    0,
                    None,
                    [],
                )
            )
            tests.extend(
                _not_run(test_id, "The disposable smoke-test environment could not be prepared.")
                for test_id in required_tests
                if not any(result.test_id == test_id for result in tests)
            )
        except Exception as error:
            tests.append(
                SmokeTestResult(
                    "smoke-runtime",
                    "FAIL",
                    _safe_provider_error(error, api_key),
                    None,
                    0,
                    None,
                    [],
                )
            )
            tests.extend(
                _not_run(test_id, "The live smoke runtime stopped unexpectedly.")
                for test_id in required_tests
                if not any(result.test_id == test_id for result in tests)
            )
        finally:
            logger.removeHandler(handler)
            if runtime is not None:
                runtime.close()

    report = _report(
        api_key_detected=bool(api_key),
        model=model_name,
        sdk_version=sdk_version,
        database_name=database_name,
        tests=tests,
        confirmation_id_exposed=confirmation_id_exposed,
    )
    json_path, markdown_path = _write_reports(report, output_dir)
    report["report_files"] = {
        "json": str(json_path),
        "markdown": str(markdown_path),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required acknowledgement before making real Gemini API requests.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for redacted JSON and Markdown reports.",
    )
    args = parser.parse_args()
    if not args.confirm_live:
        parser.error("Live Gemini smoke testing requires --confirm-live.")
    report = run_live_smoke(
        test_database_url=os.environ.get("TEST_DATABASE_URL"),
        output_dir=args.output_dir,
    )
    for test in report["tests"]:
        print(f"{test['status']} {test['test_id']}: {test['details']}")
    print(
        f"Reports: {report['report_files']['json']} and "
        f"{report['report_files']['markdown']}"
    )
    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
