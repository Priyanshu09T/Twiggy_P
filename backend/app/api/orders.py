"""Authenticated order preview, placement, retrieval, and lifecycle endpoints."""

import secrets
import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.auth import hash_token, require_current_user
from app.core.config import settings
from app.core.database import get_db
from app.models import (
    Order,
    OrderConfirmation,
    OrderItem,
    User,
)
from app.schemas.commerce import (
    OrderConfirmRequest,
    OrderItemRead,
    OrderPreviewRequest,
    OrderPreviewResponse,
    OrderRead,
    OrderStatusUpdate,
)
from app.services.commerce_service import (
    CONFIRMATION_LIFETIME_SECONDS,
    HIGH_VALUE_ORDER_CENTS,
    cart_values,
    estimate_eta,
    get_cart,
    transition_order,
    utc_now,
    validate_cart_contents,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])
simulator_router = APIRouter(prefix="/api/dev/orders", tags=["development simulator"])


def _order_read(order: Order) -> OrderRead:
    return OrderRead(
        id=order.id,
        restaurant_id=order.restaurant_id,
        status=order.status,
        subtotal=order.subtotal,
        total=order.total,
        created_at=order.created_at,
        eta_minutes=order.eta_minutes,
        eta_status=order.eta_status,
        items=[
            OrderItemRead(
                dish_id=item.dish_id,
                dish_name=item.dish_name,
                quantity=item.quantity,
                unit_price=item.unit_price,
                line_total=item.quantity * item.unit_price,
            )
            for item in order.items
        ],
    )


def _new_confirmation(
    session: Session,
    user_id: str,
    snapshot: list[dict[str, int | str]],
    total: int,
    state: str,
) -> tuple[OrderConfirmation, str]:
    secret = secrets.token_urlsafe(32)
    confirmation = OrderConfirmation(
        id=str(uuid.uuid4()),
        user_id=user_id,
        token_hash=hash_token(secret),
        snapshot=snapshot,
        total=total,
        expires_at=utc_now() + timedelta(seconds=CONFIRMATION_LIFETIME_SECONDS),
        state=state,
        consumed=False,
    )
    session.add(confirmation)
    return confirmation, secret


def _preview_response(
    user: User,
    cart_items: list,
    restaurant,
    total: int,
    confirmation_id: str | None,
    preview_id: str | None,
    expires_at,
) -> OrderPreviewResponse:
    eta_minutes, eta_status = estimate_eta(user, restaurant, cart_items)
    return OrderPreviewResponse(
        subtotal=total,
        total=total,
        budget=user.profile.default_budget,
        confirmation_required=total > HIGH_VALUE_ORDER_CENTS and confirmation_id is None,
        confirmation_id=confirmation_id,
        preview_id=preview_id,
        expires_at=expires_at,
        eta_minutes=eta_minutes,
        eta_status=eta_status,
    )


@router.post("/preview", response_model=OrderPreviewResponse)
def preview_order(
    payload: OrderPreviewRequest = OrderPreviewRequest(),
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> OrderPreviewResponse:
    """Validate current cart and issue a single-use, expiring confirmation."""
    cart = get_cart(session, current_user.id, lock=True)
    if cart is None:
        raise HTTPException(status_code=400, detail="Cart is empty")
    restaurant = validate_cart_contents(cart.items, current_user)
    snapshot, total, _ = cart_values(cart)
    if total > current_user.profile.default_budget:
        raise HTTPException(status_code=422, detail="Cart total exceeds the user's default budget")
    if payload.preview_id is not None:
        if payload.confirmed_total is None:
            raise HTTPException(status_code=422, detail="confirmed_total is required")
        challenge = session.scalar(
            select(OrderConfirmation)
            .where(
                OrderConfirmation.user_id == current_user.id,
                OrderConfirmation.token_hash == hash_token(payload.preview_id),
                OrderConfirmation.state == "PENDING_RECONFIRMATION",
                OrderConfirmation.consumed.is_(False),
            )
            .with_for_update()
        )
        now = utc_now()
        if challenge is None or challenge.expires_at <= now:
            raise HTTPException(status_code=409, detail="Preview confirmation expired or invalid")
        if challenge.snapshot != snapshot or challenge.total != total:
            raise HTTPException(status_code=409, detail="Cart changed; preview the order again")
        if payload.confirmed_total != total:
            raise HTTPException(status_code=409, detail="Confirmed total does not match the cart")
        challenge.consumed = True
        confirmation, secret = _new_confirmation(
            session, current_user.id, snapshot, total, "ACTIVE"
        )
        session.flush()
        response = _preview_response(
            current_user, cart.items, restaurant, total,
            secret, None, confirmation.expires_at
        )
        session.commit()
        return response

    if payload.confirmed_total is not None:
        raise HTTPException(status_code=422, detail="preview_id is required with confirmed_total")
    if total > HIGH_VALUE_ORDER_CENTS:
        challenge, secret = _new_confirmation(
            session, current_user.id, snapshot, total, "PENDING_RECONFIRMATION"
        )
        session.commit()
        return _preview_response(
            current_user, cart.items, restaurant, total,
            None, secret, challenge.expires_at
        )
    confirmation, secret = _new_confirmation(
        session, current_user.id, snapshot, total, "ACTIVE"
    )
    session.flush()
    response = _preview_response(
        current_user, cart.items, restaurant, total,
        secret, None, confirmation.expires_at
    )
    session.commit()
    return response


@router.post("/confirm", response_model=OrderRead, status_code=status.HTTP_201_CREATED)
def confirm_order(
    payload: OrderConfirmRequest,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> OrderRead:
    """Place exactly one order from a matching valid confirmation and cart."""
    cart = get_cart(session, current_user.id, lock=True)
    confirmation = session.scalar(
        select(OrderConfirmation)
        .where(
            OrderConfirmation.user_id == current_user.id,
            OrderConfirmation.token_hash == hash_token(payload.confirmation_id),
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    now = utc_now()
    if confirmation is not None and confirmation.state == "INVALIDATED":
        raise HTTPException(status_code=409, detail="Cart changed after preview")
    if (
        confirmation is None
        or confirmation.state != "ACTIVE"
        or confirmation.consumed
        or confirmation.expires_at <= now
    ):
        raise HTTPException(status_code=409, detail="Confirmation is invalid, expired or already used")
    if cart is None:
        raise HTTPException(status_code=409, detail="Cart changed after preview")
    restaurant = validate_cart_contents(cart.items, current_user)
    snapshot, total, restaurant_id = cart_values(cart)
    if snapshot != confirmation.snapshot or total != confirmation.total:
        raise HTTPException(status_code=409, detail="Cart changed after preview")
    if total > current_user.profile.default_budget:
        raise HTTPException(status_code=422, detail="Cart total exceeds the user's default budget")
    eta_minutes, eta_status = estimate_eta(current_user, restaurant, cart.items)
    order = Order(
        id=str(uuid.uuid4()),
        user_id=current_user.id,
        restaurant_id=restaurant_id or restaurant.id,
        status="PLACED",
        subtotal=total,
        total=total,
        created_at=now,
        eta_minutes=eta_minutes,
        eta_status=eta_status,
        items=[
            OrderItem(
                id=str(uuid.uuid4()),
                dish_id=item.dish_id,
                dish_name=item.dish.name,
                quantity=item.quantity,
                unit_price=item.dish.price,
            )
            for item in cart.items
        ],
    )
    session.add(order)
    session.flush()
    confirmation.consumed = True
    confirmation.order_id = order.id
    cart.items.clear()
    result = _order_read(order)
    session.commit()
    return result


@router.get("/{order_id}", response_model=OrderRead)
def get_order(
    order_id: str,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> OrderRead:
    """Return an order only to its owner."""
    order = session.scalar(
        select(Order)
        .where(Order.id == order_id, Order.user_id == current_user.id)
        .options(selectinload(Order.items))
    )
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return _order_read(order)


@router.get("", response_model=list[OrderRead])
def list_orders(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> list[OrderRead]:
    """Return a paginated list of the authenticated user's orders."""
    orders = session.scalars(
        select(Order)
        .where(Order.user_id == current_user.id)
        .options(selectinload(Order.items))
        .order_by(Order.created_at.desc(), Order.id)
        .limit(limit)
        .offset(offset)
    )
    return [_order_read(order) for order in orders]


@router.post("/{order_id}/cancel", response_model=OrderRead)
def cancel_order(
    order_id: str,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> OrderRead:
    """Cancel an owned order only if its current lifecycle state allows it."""
    order = session.scalar(
        select(Order)
        .where(Order.id == order_id, Order.user_id == current_user.id)
        .options(selectinload(Order.items))
        .with_for_update()
    )
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    transition_order(order, "CANCELLED")
    result = _order_read(order)
    session.commit()
    return result


@simulator_router.post("/{order_id}/status", response_model=OrderRead)
def simulate_order_status(
    order_id: str,
    payload: OrderStatusUpdate,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> OrderRead:
    """Development-only endpoint to advance an owned order's status."""
    if not settings.enable_order_simulator:
        raise HTTPException(status_code=404, detail="Not found")
    order = session.scalar(
        select(Order)
        .where(Order.id == order_id, Order.user_id == current_user.id)
        .options(selectinload(Order.items))
        .with_for_update()
    )
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    transition_order(order, payload.status)
    result = _order_read(order)
    session.commit()
    return result
