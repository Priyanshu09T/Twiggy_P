"""Restaurant API schemas."""

from pydantic import BaseModel, ConfigDict


class RestaurantRead(BaseModel):
    """Restaurant fields returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    city: str
    cuisine: str
    description: str
    lat: float
    lng: float
    rating: float
    open_hours: str
    is_open: bool
    price_band: int
