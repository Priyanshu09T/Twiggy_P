"""MCP Streamable HTTP integration tests using the official MCP client."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from httpx2 import ASGITransport, AsyncClient
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.auth.provider import AccessToken
from mcp.types import TextContent
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app import mcp_server as mcp_module
from app.core.auth import create_access_token, hash_token
from app.core.config import settings
from app.main import app
from app.models import Order, OrderConfirmation, User, UserProfile

MCP_URL = str(settings.mcp_resource_url)
INITIALIZE_REQUEST = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2026-07-28",
        "capabilities": {},
        "clientInfo": {"name": "twiggy-test-client", "version": "1.0"},
    },
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def mcp_session_factory(
    test_session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> sessionmaker[Session]:
    monkeypatch.setattr(mcp_module, "SessionLocal", test_session_factory)
    return test_session_factory


def _create_user(
    factory: sessionmaker[Session],
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    default_budget: int = 10000,
) -> tuple[str, str]:
    user_id = str(uuid.uuid4())
    access_token = create_access_token()
    with factory.begin() as session:
        session.add(User(id=user_id, token_hash=hash_token(access_token)))
        session.add(
            UserProfile(
                user_id=user_id,
                name="MCP Test",
                city="Bengaluru",
                delivery_address="1 Test Road",
                diet=diet,
                allergens=allergens or [],
                default_budget=default_budget,
            )
        )
    return user_id, access_token


@asynccontextmanager
async def _http_connected_client(token: str) -> AsyncIterator[Client]:
    headers = {"Authorization": f"Bearer {token}"}
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url=MCP_URL,
        headers=headers,
    ) as http_client:
        async with Client(
            streamable_http_client(MCP_URL, http_client=http_client)
        ) as client:
            yield client


@asynccontextmanager
async def _connected_client(user_id: str, token: str) -> AsyncIterator[Client]:
    previous_get_access_token = mcp_module.get_access_token
    mcp_module.get_access_token = lambda: AccessToken(
        token=token,
        client_id="twiggy-test",
        scopes=["twiggy:commerce"],
        resource=MCP_URL,
        subject=user_id,
    )
    try:
        async with Client(mcp_module.mcp_server, raise_exceptions=True) as client:
            yield client
    finally:
        mcp_module.get_access_token = previous_get_access_token


def _tool_error_text(result: Any) -> str:
    assert result.is_error
    return "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )


@pytest.mark.anyio
async def test_mcp_initializes_and_discovers_exact_tools() -> None:
    async with Client(mcp_module.mcp_server, raise_exceptions=True) as client:
        tools = await client.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {
            "search_restaurants",
            "get_menu",
            "add_to_cart",
            "view_cart",
            "preview_order",
            "place_order",
            "track_order",
            "cancel_order",
        }
        assert len(tools.tools) == 8
        assert all(tool.description for tool in tools.tools)
        place_schema = next(tool.input_schema for tool in tools.tools if tool.name == "place_order")
        assert "confirmation_id" in place_schema["properties"]
        assert "confirmation_id" in place_schema["required"]
        assert "user_id" not in place_schema["properties"]
        calls = {
            "search_restaurants": {},
            "get_menu": {"restaurant_id": "R001"},
            "add_to_cart": {"dish_id": "D0001", "quantity": 1},
            "view_cart": {},
            "preview_order": {},
            "place_order": {"confirmation_id": "x" * 24},
            "track_order": {"order_id": "not-an-order"},
            "cancel_order": {"order_id": "not-an-order"},
        }
        for name, arguments in calls.items():
            unauthenticated = await client.call_tool(name, arguments)
            assert unauthenticated.is_error
            assert "authentication_required" in _tool_error_text(unauthenticated)


@pytest.mark.anyio
async def test_streamable_http_authentication_and_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url=MCP_URL,
        ) as http_client:
            missing = await http_client.post(
                MCP_URL,
                json=INITIALIZE_REQUEST,
                headers={"Accept": "application/json, text/event-stream"},
            )
        monkeypatch.setattr(mcp_module, "_find_subject", lambda _: None)
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url=MCP_URL,
            headers={"Authorization": "Bearer invalid-token"},
        ) as http_client:
            invalid = await http_client.post(
                MCP_URL,
                json=INITIALIZE_REQUEST,
                headers={"Accept": "application/json, text/event-stream"},
            )
        user_id = str(uuid.uuid4())
        monkeypatch.setattr(mcp_module, "_find_subject", lambda _: user_id)
        async with _http_connected_client("valid-test-token") as client:
            tools = await client.list_tools()
    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert len(tools.tools) == 8


@pytest.mark.anyio
async def test_authenticated_restaurant_search(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        result = await client.call_tool(
            "search_restaurants",
            {
                "city": "Bengaluru",
                "cuisine": "South Indian",
                "minimum_rating": 4,
                "vegetarian_only": True,
            },
        )
    assert result.is_error is False
    restaurants = result.structured_content["restaurants"]
    assert restaurants
    assert len({row["id"] for row in restaurants}) == len(restaurants)
    assert len({row["name"].casefold() for row in restaurants}) == len(restaurants)
    assert all(row["city"] == "Bengaluru" and row["rating"] >= 4 for row in restaurants)
    assert all("description" not in row for row in restaurants)
    assert all("price_band" not in row for row in restaurants)
    assert all(row["price_range_available"] is False for row in restaurants)
    assert all(
        "no documented mapping" in row["price_range_note"].casefold()
        for row in restaurants
    )


@pytest.mark.anyio
async def test_authenticated_menu_is_profile_filtered(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory, diet="veg", allergens=["peanut"])
    async with _connected_client(user_id, token) as client:
        result = await client.call_tool("get_menu", {"restaurant_id": "R001"})
    assert result.is_error is False
    dishes = result.structured_content["dishes"]
    assert dishes
    assert all(dish["veg_type"] == "veg" for dish in dishes)
    assert all(
        "peanut" not in {allergen.casefold() for allergen in dish["allergens"]}
        for dish in dishes
    )


@pytest.mark.anyio
async def test_cart_tools_add_and_view_database_priced_items(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        added = await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 2})
        viewed = await client.call_tool("view_cart")
    assert added.is_error is False
    assert viewed.is_error is False
    assert viewed.structured_content["subtotal"] == 686
    assert viewed.structured_content["items"][0]["unit_price"] == 343


@pytest.mark.anyio
async def test_preview_and_place_order_confirmation_flow(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        preview = await client.call_tool("preview_order")
        placed = await client.call_tool(
            "place_order",
            {"confirmation_id": preview.structured_content["confirmation_id"]},
        )
    assert preview.is_error is False
    assert preview.structured_content["confirmation_id"]
    assert placed.is_error is False
    assert placed.structured_content["status"] == "PLACED"


@pytest.mark.anyio
async def test_high_value_preview_reconfirmation_is_available_through_mcp(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 7})
        first = await client.call_tool("preview_order")
        renewed = await client.call_tool(
            "preview_order",
            {
                "preview_id": first.structured_content["preview_id"],
                "confirmed_total": first.structured_content["total"],
            },
        )
    assert first.is_error is False
    assert first.structured_content["confirmation_required"] is True
    assert renewed.is_error is False
    assert renewed.structured_content["confirmation_id"]


@pytest.mark.anyio
async def test_place_order_without_confirmation_is_rejected(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    with mcp_session_factory() as session:
        orders_before = session.scalar(
            select(func.count(Order.id)).where(Order.user_id == user_id)
        )
    async with _connected_client(user_id, token) as client:
        missing = await client.call_tool("place_order", {})
        invalid = await client.call_tool(
            "place_order", {"confirmation_id": "not-a-valid-confirmation-token"}
        )
    assert missing.is_error
    assert invalid.is_error
    with mcp_session_factory() as session:
        orders_after = session.scalar(
            select(func.count(Order.id)).where(Order.user_id == user_id)
        )
    assert orders_before == 0
    assert orders_after == orders_before


@pytest.mark.anyio
async def test_expired_and_reused_confirmations_are_rejected(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        expired_preview = await client.call_tool("preview_order")
        expired_id = expired_preview.structured_content["confirmation_id"]
        with mcp_session_factory.begin() as session:
            confirmation = session.scalar(
                select(OrderConfirmation).where(OrderConfirmation.user_id == user_id)
            )
            confirmation.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        expired = await client.call_tool("place_order", {"confirmation_id": expired_id})
        fresh = await client.call_tool("preview_order")
        confirmation_id = fresh.structured_content["confirmation_id"]
        placed = await client.call_tool(
            "place_order", {"confirmation_id": confirmation_id}
        )
        replay = await client.call_tool(
            "place_order", {"confirmation_id": confirmation_id}
        )
    assert expired.is_error
    assert placed.is_error is False
    assert replay.is_error


@pytest.mark.anyio
async def test_users_cannot_access_another_users_cart_or_orders(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_a_id, user_a_token = _create_user(mcp_session_factory)
    user_b_id, user_b_token = _create_user(mcp_session_factory)
    async with _connected_client(user_a_id, user_a_token) as user_a:
        await user_a.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        preview = await user_a.call_tool("preview_order")
        order = await user_a.call_tool(
            "place_order",
            {"confirmation_id": preview.structured_content["confirmation_id"]},
        )
    async with _connected_client(user_b_id, user_b_token) as user_b:
        cart_b = await user_b.call_tool("view_cart")
        order_b = await user_b.call_tool(
            "track_order", {"order_id": order.structured_content["id"]}
        )
    assert cart_b.structured_content["items"] == []
    assert order_b.is_error
    assert "not_found" in _tool_error_text(order_b)


@pytest.mark.anyio
async def test_diet_and_allergen_guardrails_are_enforced_by_mcp(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory, diet="veg", allergens=["peanut"])
    async with _connected_client(user_id, token) as client:
        egg = await client.call_tool("add_to_cart", {"dish_id": "D0002", "quantity": 1})
        peanut = await client.call_tool("add_to_cart", {"dish_id": "D0010", "quantity": 1})
        menu = await client.call_tool("get_menu", {"restaurant_id": "R001"})
    assert egg.is_error
    assert peanut.is_error
    assert "D0010" not in {
        dish["id"] for dish in menu.structured_content["dishes"]
    }


@pytest.mark.anyio
async def test_closed_restaurant_dish_cannot_be_added(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        result = await client.call_tool("add_to_cart", {"dish_id": "D0301", "quantity": 1})
    assert result.is_error
    assert "closed" in _tool_error_text(result).casefold()


@pytest.mark.anyio
async def test_cart_change_invalidates_confirmation_through_mcp(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        preview = await client.call_tool("preview_order")
        confirmation_id = preview.structured_content["confirmation_id"]
        assert confirmation_id
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        rejected = await client.call_tool(
            "place_order", {"confirmation_id": confirmation_id}
        )
    assert rejected.is_error
    assert "cart changed" in _tool_error_text(rejected).casefold()


@pytest.mark.anyio
async def test_order_tracking_and_cancellation_use_existing_lifecycle(
    mcp_session_factory: sessionmaker[Session]
) -> None:
    user_id, token = _create_user(mcp_session_factory)
    async with _connected_client(user_id, token) as client:
        await client.call_tool("add_to_cart", {"dish_id": "D0001", "quantity": 1})
        preview = await client.call_tool("preview_order")
        placed = await client.call_tool(
            "place_order",
            {"confirmation_id": preview.structured_content["confirmation_id"]},
        )
        tracked = await client.call_tool(
            "track_order", {"order_id": placed.structured_content["id"]}
        )
        cancelled = await client.call_tool(
            "cancel_order", {"order_id": placed.structured_content["id"]}
        )
    assert tracked.structured_content["status"] == "PLACED"
    assert cancelled.is_error is False
    assert cancelled.structured_content["status"] == "CANCELLED"
