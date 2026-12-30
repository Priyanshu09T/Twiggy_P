"""Authenticated user's active cart endpoints."""

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import require_current_user
from app.core.database import get_db
from app.models import Cart, CartItem, Dish, User
from app.schemas.commerce import CartItemCreate, CartItemRead, CartItemUpdate, CartRead
from app.services.commerce_service import (
    cart_values,
    get_cart,
    invalidate_user_confirmations,
    validate_dish_for_profile,
)

router = APIRouter(prefix="/api/cart", tags=["cart"])


def _read_cart(cart: Cart | None) -> CartRead:
    _, subtotal, restaurant_id = cart_values(cart)
    if cart is None:
        return CartRead(restaurant_id=None, items=[], subtotal=0, total=0)
    lines = [
        CartItemRead(
            item_id=item.id,
            dish_id=item.dish_id,
            name=item.dish.name,
            quantity=item.quantity,
            unit_price=item.dish.price,
            line_total=item.quantity * item.dish.price,
        )
        for item in sorted(cart.items, key=lambda row: row.dish_id)
    ]
    return CartRead(
        restaurant_id=restaurant_id,
        items=lines,
        subtotal=subtotal,
        total=subtotal,
    )


@router.post("/items", response_model=CartRead, status_code=status.HTTP_200_OK)
def add_cart_item(
    payload: CartItemCreate,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> CartRead:
    """Add a real dish, validating profile, restaurant and quantity."""
    dish = session.get(Dish, payload.dish_id)
    if dish is None:
        raise HTTPException(status_code=404, detail="Dish not found")
    validate_dish_for_profile(dish, current_user)
    if not dish.restaurant.is_open:
        raise HTTPException(status_code=409, detail="Restaurant is closed")

    cart = get_cart(session, current_user.id, lock=True)
    if cart is None:
        cart = Cart(id=str(uuid.uuid4()), user_id=current_user.id)
        session.add(cart)
        session.flush()
    existing_restaurants = {item.dish.restaurant_id for item in cart.items}
    if existing_restaurants and dish.restaurant_id not in existing_restaurants:
        raise HTTPException(
            status_code=409,
            detail="Cart already contains another restaurant; clear it before switching",
        )
    existing_item = next((item for item in cart.items if item.dish_id == dish.id), None)
    if existing_item is not None:
        quantity = existing_item.quantity + payload.quantity
        if quantity > 99:
            raise HTTPException(status_code=422, detail="Quantity cannot exceed 99")
        existing_item.quantity = quantity
    else:
        cart.items.append(
            CartItem(
                id=str(uuid.uuid4()),
                cart_id=cart.id,
                dish_id=dish.id,
                quantity=payload.quantity,
                dish=dish,
            )
        )
    invalidate_user_confirmations(session, current_user.id)
    session.commit()
    return _read_cart(get_cart(session, current_user.id))


@router.get("", response_model=CartRead)
def read_cart(
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> CartRead:
    """Return only the authenticated user's cart and database-derived totals."""
    return _read_cart(get_cart(session, current_user.id))


@router.put("/items/{item_id}", response_model=CartRead)
def update_cart_item(
    item_id: str,
    payload: CartItemUpdate,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> CartRead:
    """Set an owned cart item's quantity after repeating all safety checks."""
    cart = get_cart(session, current_user.id, lock=True)
    item = next((row for row in cart.items if row.id == item_id), None) if cart else None
    if item is None:
        raise HTTPException(status_code=404, detail="Cart item not found")
    validate_dish_for_profile(item.dish, current_user)
    if not item.dish.restaurant.is_open:
        raise HTTPException(status_code=409, detail="Restaurant is closed")
    item.quantity = payload.quantity
    invalidate_user_confirmations(session, current_user.id)
    session.commit()
    return _read_cart(get_cart(session, current_user.id))


@router.delete("/items/{item_id}", response_model=CartRead)
def delete_cart_item(
    item_id: str,
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> CartRead:
    """Delete an item only from the authenticated user's cart."""
    cart = get_cart(session, current_user.id, lock=True)
    item = next((row for row in cart.items if row.id == item_id), None) if cart else None
    if item is None:
        raise HTTPException(status_code=404, detail="Cart item not found")
    cart.items.remove(item)
    invalidate_user_confirmations(session, current_user.id)
    session.commit()
    return _read_cart(get_cart(session, current_user.id))


@router.delete("", response_model=CartRead)
def clear_cart(
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> CartRead:
    """Clear the authenticated user's cart."""
    cart = get_cart(session, current_user.id, lock=True)
    if cart is not None:
        cart.items.clear()
        invalidate_user_confirmations(session, current_user.id)
        session.commit()
    return _read_cart(get_cart(session, current_user.id))
