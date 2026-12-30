"""Restaurant and menu endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.auth import optional_current_user
from app.core.database import get_db
from app.models import Dish, Restaurant
from app.schemas.dish import DishRead
from app.schemas.restaurant import RestaurantRead
from app.services.commerce_service import profile_allows_dish
from app.models import User

router = APIRouter(prefix="/api/restaurants", tags=["restaurants"])


@router.get("", response_model=list[RestaurantRead])
def list_restaurants(
    city: str | None = None,
    cuisine: str | None = None,
    minimum_rating: float | None = Query(default=None, ge=0, le=5),
    maximum_price_band: int | None = Query(default=None, ge=1, le=4),
    is_open: bool | None = None,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_db),
) -> list[Restaurant]:
    """Return a filtered page of restaurants ordered by their source IDs."""
    statement = select(Restaurant)
    if city is not None:
        statement = statement.where(Restaurant.city.ilike(city))
    if cuisine is not None:
        statement = statement.where(Restaurant.cuisine.ilike(cuisine))
    if minimum_rating is not None:
        statement = statement.where(Restaurant.rating >= minimum_rating)
    if maximum_price_band is not None:
        statement = statement.where(Restaurant.price_band <= maximum_price_band)
    if is_open is not None:
        statement = statement.where(Restaurant.is_open.is_(is_open))
    statement = statement.order_by(Restaurant.id).limit(limit).offset(offset)
    return list(session.scalars(statement))


@router.get("/{restaurant_id}", response_model=RestaurantRead)
def get_restaurant(
    restaurant_id: str,
    session: Session = Depends(get_db),
) -> Restaurant:
    """Return one restaurant or a 404 response."""
    restaurant = session.get(Restaurant, restaurant_id)
    if restaurant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Restaurant not found")
    return restaurant


@router.get("/{restaurant_id}/menu", response_model=list[DishRead])
def get_restaurant_menu(
    restaurant_id: str,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User | None = Depends(optional_current_user),
    session: Session = Depends(get_db),
) -> list[Dish]:
    """Return a page of menu items for an existing restaurant."""
    if session.get(Restaurant, restaurant_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Restaurant not found")
    statement = (
        select(Dish)
        .where(Dish.restaurant_id == restaurant_id)
        .order_by(Dish.id)
    )
    if current_user is None:
        statement = statement.limit(limit).offset(offset)
        return list(session.scalars(statement))
    dishes = list(session.scalars(statement))
    dishes = [dish for dish in dishes if profile_allows_dish(dish, current_user)]
    return dishes[offset : offset + limit]
