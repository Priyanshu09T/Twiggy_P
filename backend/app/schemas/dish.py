"""Dish API schemas."""

from pydantic import BaseModel, ConfigDict


class DishRead(BaseModel):
    """Dish fields returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    restaurant_id: str
    name: str
    veg_type: str
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float
