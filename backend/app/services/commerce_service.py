"""Shared commerce validation, pricing, ETA, and order lifecycle logic."""

import math
from datetime import datetime, timezone
from typing import Iterable

from fastapi import HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session, joinedload, selectinload

from app.models import (
    Cart,
    CartItem,
    Dish,
    Order,
    OrderConfirmation,
    Restaurant,
    User,
)

ALLOWED_DISH_TYPES_BY_DIET = {
    "veg": {"veg"},
    "jain": {"veg"},
    "eggetarian": {"veg", "egg"},
    "nonveg": {"veg", "egg", "nonveg"},
}
ORDER_TRANSITIONS = {
    "PLACED": {"ACCEPTED", "CANCELLED"},
    "ACCEPTED": {"PREPARING", "CANCELLED"},
    "PREPARING": {"OUT_FOR_DELIVERY"},
    "OUT_FOR_DELIVERY": {"DELIVERED"},
    "DELIVERED": set(),
    "CANCELLED": set(),
}
CONFIRMATION_LIFETIME_SECONDS = 300
HIGH_VALUE_ORDER_CENTS = 2000
ESTIMATED_TRAVEL_SPEED_KMH = 20


def validate_dish_for_profile(dish: Dish, user: User) -> None:
    """Raise if a dish violates the stored dietary or allergen profile."""
    profile = user.profile
    allowed_types = ALLOWED_DISH_TYPES_BY_DIET[profile.diet]
    if dish.veg_type not in allowed_types or (
        profile.diet == "jain" and not dish.jain_friendly
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{dish.name} does not meet the user's dietary profile",
        )
    prohibited = {value.casefold() for value in profile.allergens}
    found = prohibited.intersection(value.casefold() for value in dish.allergens)
    if found:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{dish.name} contains a profile-excluded allergen",
        )


def profile_allows_dish(dish: Dish, user: User) -> bool:
    """Return whether a dish matches the profile without raising an API error."""
    try:
        validate_dish_for_profile(dish, user)
    except HTTPException:
        return False
    return True


def validate_cart_contents(items: Iterable[CartItem], user: User) -> Restaurant:
    """Validate all cart dishes and return their single open restaurant."""
    item_list = list(items)
    if not item_list:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cart is empty")
    restaurant_ids = {item.dish.restaurant_id for item in item_list}
    if len(restaurant_ids) != 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cart contains dishes from multiple restaurants; clear it before switching",
        )
    for item in item_list:
        validate_dish_for_profile(item.dish, user)
        if not 1 <= item.quantity <= 99:
            raise HTTPException(status_code=422, detail="Quantity must be between 1 and 99")
    restaurant = item_list[0].dish.restaurant
    if not restaurant.is_open:
        raise HTTPException(status_code=409, detail="Restaurant is closed")
    return restaurant


def get_cart(session: Session, user_id: str, *, lock: bool = False) -> Cart | None:
    """Load a user's cart with its real database dishes and restaurant records."""
    statement = (
        select(Cart)
        .where(Cart.user_id == user_id)
        .options(
            selectinload(Cart.items)
            .joinedload(CartItem.dish)
            .joinedload(Dish.restaurant)
        )
    )
    if lock:
        statement = statement.with_for_update()
    return session.scalar(statement)


def invalidate_user_confirmations(session: Session, user_id: str) -> None:
    """Invalidate every outstanding preview as soon as its cart is mutated."""
    session.execute(
        update(OrderConfirmation)
        .where(
            OrderConfirmation.user_id == user_id,
            OrderConfirmation.consumed.is_(False),
            OrderConfirmation.state.in_(("ACTIVE", "PENDING_RECONFIRMATION")),
        )
        .values(state="INVALIDATED")
    )


def cart_values(cart: Cart | None) -> tuple[list[dict[str, int | str]], int, str | None]:
    """Build a stable price-bound cart snapshot and subtotal from DB prices."""
    if cart is None or not cart.items:
        return [], 0, None
    items = sorted(cart.items, key=lambda item: item.dish_id)
    snapshot = [
        {"dish_id": item.dish_id, "quantity": item.quantity, "unit_price": item.dish.price}
        for item in items
    ]
    subtotal = sum(item.quantity * item.dish.price for item in items)
    return snapshot, subtotal, items[0].dish.restaurant_id


def estimate_eta(user: User, restaurant: Restaurant, items: Iterable[CartItem]) -> tuple[int | None, str]:
    """Estimate prep plus straight-line travel at 20 km/h; not a route ETA."""
    profile = user.profile
    if profile.latitude is None or profile.longitude is None:
        return None, "unavailable"
    preparation = max(item.dish.prep_minutes for item in items)
    lat1, lat2 = math.radians(profile.latitude), math.radians(restaurant.lat)
    delta_lat = lat2 - lat1
    delta_lng = math.radians(restaurant.lng - profile.longitude)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lng / 2) ** 2
    )
    haversine = min(1.0, max(0.0, haversine))
    distance_km = 6371 * 2 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine))
    travel_minutes = math.ceil(distance_km / ESTIMATED_TRAVEL_SPEED_KMH * 60)
    return preparation + travel_minutes, "estimated"


def transition_order(order: Order, next_status: str) -> None:
    """Apply a valid forward lifecycle transition or reject it."""
    if next_status not in ORDER_TRANSITIONS.get(order.status, set()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Invalid order status transition: {order.status} to {next_status}",
        )
    order.status = next_status


def utc_now() -> datetime:
    """Return an aware UTC timestamp."""
    return datetime.now(timezone.utc)
