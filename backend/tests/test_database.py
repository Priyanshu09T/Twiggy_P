"""Integration tests requiring an explicitly configured disposable test database."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from app.models import Order, OrderConfirmation
from app.models import User
from app.core.auth import hash_token
from app.core.config import settings
from app.models import Dish, Restaurant
from app.services.commerce_service import estimate_eta, transition_order, validate_dish_for_profile
from app.services.dataset_service import load_dataset, record_counts

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_database_connection(test_session_factory: sessionmaker[Session]) -> None:
    """Verify PostgreSQL can execute a simple query."""
    with test_session_factory() as session:
        assert session.execute(text("SELECT 1")).scalar_one() == 1


def test_source_dataset_counts() -> None:
    """Validate expected dataset totals, per-restaurant menus, and CSV parity."""
    dataset = load_dataset(PROJECT_ROOT / "dataset")
    dish_counts: dict[str, int] = {}
    for dish in dataset.dishes:
        restaurant_id = str(dish["restaurant_id"])
        dish_counts[restaurant_id] = dish_counts.get(restaurant_id, 0) + 1

    assert len(dataset.restaurants) == 120
    assert len(dataset.dishes) == 3000
    assert set(dish_counts.values()) == {25}
    assert dataset.warnings == []


def test_restaurant_retrieval(client: TestClient) -> None:
    """Retrieve a known restaurant through the API."""
    response = client.get("/api/restaurants/R001")
    assert response.status_code == 200
    assert response.json()["id"] == "R001"


def test_restaurant_menu_retrieval(client: TestClient) -> None:
    """Retrieve the source menu records for a known restaurant."""
    response = client.get("/api/restaurants/R001/menu")
    assert response.status_code == 200
    assert len(response.json()) == 25
    assert all(dish["restaurant_id"] == "R001" for dish in response.json())


def test_dish_retrieval(client: TestClient) -> None:
    """Retrieve a known dish through the API."""
    response = client.get("/api/dishes/D0001")
    assert response.status_code == 200
    assert response.json()["id"] == "D0001"


def test_invalid_restaurant_id_returns_404(client: TestClient) -> None:
    """Return 404 for a restaurant ID absent from the source dataset."""
    response = client.get("/api/restaurants/UNKNOWN")
    assert response.status_code == 404


def test_dataset_record_counts(test_session_factory: sessionmaker[Session]) -> None:
    """Verify imported source record totals in the isolated test database."""
    with test_session_factory() as session:
        assert record_counts(session) == (120, 3000)


def _create_user(
    client: TestClient,
    *,
    diet: str = "veg",
    allergens: list[str] | None = None,
    default_budget: int = 10000,
) -> tuple[str, dict[str, str]]:
    response = client.post(
        "/api/users",
        json={
            "name": "Test User",
            "city": "Bengaluru",
            "delivery_address": "1 Test Road",
            "diet": diet,
            "allergens": allergens or [],
            "default_budget": default_budget,
        },
    )
    assert response.status_code == 201
    data = response.json()
    return data["user_id"], {"Authorization": f"Bearer {data['access_token']}"}


def test_restaurant_filtering(client: TestClient) -> None:
    response = client.get(
        "/api/restaurants",
        params={
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "minimum_rating": 4,
            "maximum_price_band": 2,
            "is_open": True,
            "limit": 10,
            "offset": 0,
        },
    )
    assert response.status_code == 200
    assert response.json()
    assert all(
        row["city"] == "Bengaluru"
        and row["cuisine"] == "South Indian"
        and row["rating"] >= 4
        and row["price_band"] <= 2
        and row["is_open"]
        for row in response.json()
    )


def test_profile_filters_dishes_by_diet_and_allergens(client: TestClient) -> None:
    _, headers = _create_user(client, diet="veg", allergens=["PEANUT"])
    response = client.get("/api/dishes", params={"restaurant_id": "R001"}, headers=headers)
    assert response.status_code == 200
    assert all(dish["veg_type"] == "veg" for dish in response.json())
    assert all("peanut" not in [value.casefold() for value in dish["allergens"]] for dish in response.json())
    assert "D0002" not in {dish["id"] for dish in response.json()}
    assert "D0010" not in {dish["id"] for dish in response.json()}


def test_cart_calculates_database_prices_and_enforces_ownership(client: TestClient) -> None:
    _, owner_headers = _create_user(client)
    _, other_headers = _create_user(client)
    added = client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 2},
        headers=owner_headers,
    )
    assert added.status_code == 200
    cart = client.get("/api/cart", headers=owner_headers).json()
    assert cart["subtotal"] == 2 * 343
    assert cart["items"][0]["unit_price"] == 343
    assert client.get("/api/cart", headers=other_headers).json()["items"] == []
    item_id = cart["items"][0]["item_id"]
    assert client.put(
        f"/api/cart/items/{item_id}",
        json={"quantity": 3},
        headers=other_headers,
    ).status_code == 404


def test_closed_restaurant_rejects_cart_addition(client: TestClient) -> None:
    _, headers = _create_user(client)
    response = client.post(
        "/api/cart/items",
        json={"dish_id": "D0301", "quantity": 1},
        headers=headers,
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "Restaurant is closed"


def test_order_preview_confirmation_and_duplicate_prevention(client: TestClient) -> None:
    _, headers = _create_user(client)
    assert client.post(
        "/api/cart/items",
        json={"dish_id": "D0001", "quantity": 1},
        headers=headers,
    ).status_code == 200
    preview = client.post("/api/orders/preview", json={}, headers=headers)
    assert preview.status_code == 200
    assert preview.json()["total"] == 343
    assert preview.json()["eta_status"] == "unavailable"
    confirmation_id = preview.json()["confirmation_id"]
    assert confirmation_id
    placed = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": confirmation_id},
        headers=headers,
    )
    assert placed.status_code == 201
    assert placed.json()["status"] == "PLACED"
    replay = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": confirmation_id},
        headers=headers,
    )
    assert replay.status_code == 409


def test_changed_cart_invalidates_order_confirmation(client: TestClient) -> None:
    _, headers = _create_user(client)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    confirmation_id = client.post("/api/orders/preview", json={}, headers=headers).json()[
        "confirmation_id"
    ]
    client.post("/api/cart/items", json={"dish_id": "D0003", "quantity": 1}, headers=headers)
    response = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": confirmation_id},
        headers=headers,
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "Cart changed after preview"


def test_expired_confirmation_is_rejected(
    client: TestClient, test_session_factory: sessionmaker[Session]
) -> None:
    _, headers = _create_user(client)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers)
    confirmation_id = client.post("/api/orders/preview", json={}, headers=headers).json()[
        "confirmation_id"
    ]
    token = headers["Authorization"].replace("Bearer ", "", 1)

    with test_session_factory.begin() as session:
        user = session.scalar(select(User).where(User.token_hash == hash_token(token)))
        confirmation = session.scalar(
            select(OrderConfirmation).where(OrderConfirmation.user_id == user.id)
        )
        confirmation.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    response = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": confirmation_id},
        headers=headers,
    )
    assert response.status_code == 409


def test_high_value_order_requires_renewed_confirmation(client: TestClient) -> None:
    _, headers = _create_user(client, default_budget=10000)
    client.post("/api/cart/items", json={"dish_id": "D0001", "quantity": 7}, headers=headers)
    first = client.post("/api/orders/preview", json={}, headers=headers).json()
    assert first["total"] > 2000
    assert first["confirmation_required"] is True
    assert first["confirmation_id"] is None
    renewed = client.post(
        "/api/orders/preview",
        json={"preview_id": first["preview_id"], "confirmed_total": first["total"]},
        headers=headers,
    )
    assert renewed.status_code == 200
    assert renewed.json()["confirmation_id"]
    placed = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": renewed.json()["confirmation_id"]},
        headers=headers,
    )
    assert placed.status_code == 201


def test_invalid_order_lifecycle_transition_is_rejected() -> None:
    order = Order(id="test-order", status="DELIVERED")
    with pytest.raises(HTTPException) as error:
        transition_order(order, "PREPARING")
    assert error.value.status_code == 409


@pytest.mark.parametrize(
    ("diet", "veg_type", "jain_friendly", "allowed"),
    [
        ("veg", "egg", False, False),
        ("jain", "veg", False, False),
        ("jain", "veg", True, True),
        ("eggetarian", "egg", False, True),
        ("nonveg", "nonveg", False, True),
    ],
)
def test_diet_guardrails(diet: str, veg_type: str, jain_friendly: bool, allowed: bool) -> None:
    user = SimpleNamespace(profile=SimpleNamespace(diet=diet, allergens=[]))
    dish = SimpleNamespace(
        name="Sample dish",
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        allergens=[],
    )
    if allowed:
        validate_dish_for_profile(dish, user)
    else:
        with pytest.raises(HTTPException) as error:
            validate_dish_for_profile(dish, user)
        assert error.value.status_code == 422


def test_allergen_guardrail_is_case_insensitive() -> None:
    user = SimpleNamespace(profile=SimpleNamespace(diet="veg", allergens=["PeAnUt"]))
    dish = SimpleNamespace(
        name="Sample dish",
        veg_type="veg",
        jain_friendly=False,
        allergens=["peanut"],
    )
    with pytest.raises(HTTPException) as error:
        validate_dish_for_profile(dish, user)
    assert error.value.status_code == 422


def test_profile_retrieval_update_address_and_isolation(client: TestClient) -> None:
    user_id, owner_headers = _create_user(
        client, diet="veg", allergens=["peanut"], default_budget=1200
    )
    _, other_headers = _create_user(client)

    fetched = client.get(f"/api/users/{user_id}", headers=owner_headers)
    assert fetched.status_code == 200
    assert fetched.json()["profile"]["diet"] == "veg"
    assert fetched.json()["profile"]["allergens"] == ["peanut"]
    assert fetched.json()["profile"]["default_budget"] == 1200

    assert client.get(f"/api/users/{user_id}", headers=other_headers).status_code == 404
    assert (
        client.put(
            f"/api/users/{user_id}/profile",
            json={
                "name": "Unauthorized",
                "city": "Mumbai",
                "delivery_address": "9 Bad Road",
                "diet": "nonveg",
                "allergens": [],
                "default_budget": 500,
            },
            headers=other_headers,
        ).status_code
        == 404
    )

    updated = client.put(
        f"/api/users/{user_id}/profile",
        json={
            "name": "Updated User",
            "city": "Mumbai",
            "delivery_address": "42 Marine Drive",
            "latitude": 18.9432,
            "longitude": 72.8235,
            "diet": "jain",
            "allergens": ["dairy"],
            "default_budget": 2500,
        },
        headers=owner_headers,
    )
    assert updated.status_code == 200
    profile = updated.json()
    assert profile["delivery_address"] == "42 Marine Drive"
    assert profile["latitude"] == pytest.approx(18.9432)
    assert profile["longitude"] == pytest.approx(72.8235)
    assert profile["diet"] == "jain"
    assert profile["allergens"] == ["dairy"]
    assert profile["default_budget"] == 2500

    re_fetched = client.get(f"/api/users/{user_id}", headers=owner_headers)
    assert re_fetched.status_code == 200
    assert re_fetched.json()["profile"]["delivery_address"] == "42 Marine Drive"
    assert re_fetched.json()["profile"]["diet"] == "jain"


def test_dish_price_and_diet_filters(client: TestClient) -> None:
    response = client.get(
        "/api/dishes",
        params={"restaurant_id": "R001", "veg_type": "veg", "maximum_price": 300},
    )
    assert response.status_code == 200
    dishes = response.json()
    assert all(dish["veg_type"] == "veg" and dish["price"] <= 300 for dish in dishes)


def test_coordinate_based_eta_calculation_unit_and_api(
    client: TestClient, test_session_factory: sessionmaker[Session]
) -> None:
    import math

    with test_session_factory() as session:
        dish_a = session.get(Dish, "D0001")
        dish_b = session.get(Dish, "D0003")
        restaurant = session.get(Restaurant, "R001")
        assert dish_a is not None and dish_b is not None and restaurant is not None
        r_lat, r_lng = restaurant.lat, restaurant.lng
        max_prep = max(dish_a.prep_minutes, dish_b.prep_minutes)

    # Zero-distance unit check -> travel time is 0, ETA equals longest prep time
    same_spot_user = SimpleNamespace(
        profile=SimpleNamespace(latitude=r_lat, longitude=r_lng)
    )
    eta_same, status_same = estimate_eta(
        same_spot_user,
        SimpleNamespace(lat=r_lat, lng=r_lng),
        [SimpleNamespace(dish=SimpleNamespace(prep_minutes=max_prep))],
    )
    assert status_same == "estimated"
    assert eta_same == max_prep

    # Missing coordinate unit check -> unavailable
    no_coord_user = SimpleNamespace(
        profile=SimpleNamespace(latitude=None, longitude=None)
    )
    assert estimate_eta(no_coord_user, SimpleNamespace(lat=r_lat, lng=r_lng), []) == (
        None,
        "unavailable",
    )

    # Offset user coordinates via full REST preview + confirm flow
    u_lat, u_lng = r_lat + 0.05, r_lng + 0.05
    lat1, lat2 = math.radians(u_lat), math.radians(r_lat)
    dlat = lat2 - lat1
    dlng = math.radians(r_lng - u_lng)
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    distance_km = 6371 * 2 * math.atan2(math.sqrt(h), math.sqrt(1 - h))
    expected_eta = max_prep + math.ceil(distance_km / 20 * 60)

    created = client.post(
        "/api/users",
        json={
            "name": "ETA User",
            "city": "Bengaluru",
            "delivery_address": "10 MG Road",
            "latitude": u_lat,
            "longitude": u_lng,
            "diet": "veg",
            "allergens": [],
            "default_budget": 10000,
        },
    )
    assert created.status_code == 201
    headers = {"Authorization": f"Bearer {created.json()['access_token']}"}
    assert client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers
    ).status_code == 200
    assert client.post(
        "/api/cart/items", json={"dish_id": "D0003", "quantity": 1}, headers=headers
    ).status_code == 200

    preview = client.post("/api/orders/preview", json={}, headers=headers)
    assert preview.status_code == 200
    assert preview.json()["eta_status"] == "estimated"
    assert preview.json()["eta_minutes"] == expected_eta

    placed = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": preview.json()["confirmation_id"]},
        headers=headers,
    )
    assert placed.status_code == 201
    assert placed.json()["eta_status"] == "estimated"
    assert placed.json()["eta_minutes"] == expected_eta


def test_order_simulator_disabled_and_enabled_lifecycle(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, owner_headers = _create_user(client)
    _, other_headers = _create_user(client)
    assert client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=owner_headers
    ).status_code == 200
    confirmation_id = client.post(
        "/api/orders/preview", json={}, headers=owner_headers
    ).json()["confirmation_id"]
    order = client.post(
        "/api/orders/confirm",
        json={"confirmation_id": confirmation_id},
        headers=owner_headers,
    ).json()
    order_id = order["id"]
    assert order["status"] == "PLACED"

    # Disabled by default -> 404
    monkeypatch.setattr(settings, "enable_order_simulator", False)
    disabled = client.post(
        f"/api/dev/orders/{order_id}/status",
        json={"status": "ACCEPTED"},
        headers=owner_headers,
    )
    assert disabled.status_code == 404

    # Enabled -> enforces ownership and strict forward lifecycle
    monkeypatch.setattr(settings, "enable_order_simulator", True)
    assert (
        client.post(
            f"/api/dev/orders/{order_id}/status",
            json={"status": "ACCEPTED"},
            headers=other_headers,
        ).status_code
        == 404
    )
    assert (
        client.post(
            f"/api/dev/orders/{order_id}/status",
            json={"status": "DELIVERED"},
            headers=owner_headers,
        ).status_code
        == 409
    )

    for next_status in ("ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"):
        step = client.post(
            f"/api/dev/orders/{order_id}/status",
            json={"status": next_status},
            headers=owner_headers,
        )
        assert step.status_code == 200
        assert step.json()["status"] == next_status

    # Terminal state rejects further transitions
    assert (
        client.post(
            f"/api/dev/orders/{order_id}/status",
            json={"status": "CANCELLED"},
            headers=owner_headers,
        ).status_code
        == 409
    )
