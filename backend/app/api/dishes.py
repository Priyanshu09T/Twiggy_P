"""Dish detail and filtered list endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.auth import optional_current_user
from app.core.database import get_db
from app.models import Dish, User
from app.schemas.dish import DishRead
from app.services.commerce_service import profile_allows_dish

router = APIRouter(prefix="/api/dishes", tags=["dishes"])


@router.get("/{dish_id}", response_model=DishRead)
def get_dish(
    dish_id: str,
    current_user: User | None = Depends(optional_current_user),
    session: Session = Depends(get_db),
) -> Dish:
    """Return one dish or a 404 response."""
    dish = session.get(Dish, dish_id)
    if dish is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dish not found")
    if current_user is not None and not profile_allows_dish(dish, current_user):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dish not available for the dietary profile",
        )
    return dish


@router.get("", response_model=list[DishRead])
def list_dishes(
    restaurant_id: str | None = None,
    veg_type: str | None = Query(default=None, pattern="^(veg|egg|nonveg)$"),
    jain_friendly: bool | None = None,
    maximum_price: int | None = Query(default=None, ge=0),
    allergens_to_exclude: list[str] = Query(default=[]),
    maximum_spice_level: int | None = Query(default=None, ge=0, le=5),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User | None = Depends(optional_current_user),
    session: Session = Depends(get_db),
) -> list[Dish]:
    """Return menu dishes filtered by explicit and optional profile rules."""
    statement = select(Dish)
    if restaurant_id is not None:
        statement = statement.where(Dish.restaurant_id == restaurant_id)
    if veg_type is not None:
        statement = statement.where(Dish.veg_type == veg_type)
    if jain_friendly is not None:
        statement = statement.where(Dish.jain_friendly.is_(jain_friendly))
    if maximum_price is not None:
        statement = statement.where(Dish.price <= maximum_price)
    if maximum_spice_level is not None:
        statement = statement.where(Dish.spice_level <= maximum_spice_level)
    dishes = list(session.scalars(statement.order_by(Dish.id)))
    excluded = {item.casefold() for item in allergens_to_exclude}
    if current_user is not None:
        excluded.update(item.casefold() for item in current_user.profile.allergens)
    if excluded:
        dishes = [
            dish
            for dish in dishes
            if not excluded.intersection(allergen.casefold() for allergen in dish.allergens)
        ]
    if current_user is not None:
        dishes = [dish for dish in dishes if profile_allows_dish(dish, current_user)]
    return dishes[offset : offset + limit]
