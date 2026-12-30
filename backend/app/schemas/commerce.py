"""User, cart, and order request/response schemas."""

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _validate_and_normalize_email(value: str) -> str:
    normalized = value.strip().lower()
    if len(normalized) > 254 or not _EMAIL_RE.match(normalized):
        raise ValueError("Enter a valid email address")
    return normalized

Diet = Literal["veg", "jain", "eggetarian", "nonveg"]
OrderStatus = Literal[
    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
]


class UserProfileInput(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    city: str = Field(min_length=1, max_length=100)
    delivery_address: str = Field(min_length=1, max_length=500)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    diet: Diet
    allergens: list[str] = Field(default_factory=list, max_length=100)
    default_budget: int = Field(ge=0, le=1_000_000)

    @model_validator(mode="after")
    def coordinates_are_a_pair(self) -> "UserProfileInput":
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be provided together")
        return self


class UserProfileRead(UserProfileInput):
    model_config = ConfigDict(from_attributes=True)

    user_id: str


class UserCreateResponse(BaseModel):
    user_id: str
    access_token: str
    profile: UserProfileRead


class UserRead(BaseModel):
    user_id: str
    email: str | None = None
    profile: UserProfileRead


class AuthRegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    city: str = Field(default="Bengaluru", min_length=1, max_length=100)
    delivery_address: str = Field(default="Not specified", min_length=1, max_length=500)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    diet: Diet = "veg"
    allergens: list[str] = Field(default_factory=list, max_length=100)
    default_budget: int = Field(default=5000, ge=0, le=1_000_000)

    @field_validator("name", "city", "delivery_address")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank")
        return stripped

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return _validate_and_normalize_email(value)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Password cannot be blank")
        if len(value) < 8:
            raise ValueError("Password must be at least 8 characters")
        return value

    @model_validator(mode="after")
    def coordinates_are_a_pair(self) -> "AuthRegisterRequest":
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("latitude and longitude must be provided together")
        return self


class AuthLoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return _validate_and_normalize_email(value)


class AuthResponse(BaseModel):
    user_id: str
    email: str | None = None
    access_token: str
    profile: UserProfileRead


class CartItemCreate(BaseModel):
    dish_id: str = Field(min_length=1, max_length=32)
    quantity: int = Field(ge=1, le=99)


class CartItemUpdate(BaseModel):
    quantity: int = Field(ge=1, le=99)


class CartItemRead(BaseModel):
    item_id: str
    dish_id: str
    name: str
    quantity: int
    unit_price: int
    line_total: int


class CartRead(BaseModel):
    restaurant_id: str | None
    items: list[CartItemRead]
    subtotal: int
    total: int


class OrderPreviewRequest(BaseModel):
    preview_id: str | None = None
    confirmed_total: int | None = Field(default=None, ge=0)


class OrderPreviewResponse(BaseModel):
    subtotal: int
    total: int
    budget: int
    confirmation_required: bool
    confirmation_id: str | None = None
    preview_id: str | None = None
    expires_at: datetime | None = None
    eta_minutes: int | None
    eta_status: Literal["estimated", "unavailable"]


class OrderConfirmRequest(BaseModel):
    confirmation_id: str = Field(min_length=20, max_length=128)


class OrderItemRead(BaseModel):
    dish_id: str
    dish_name: str
    quantity: int
    unit_price: int
    line_total: int


class OrderRead(BaseModel):
    id: str
    restaurant_id: str
    status: OrderStatus
    subtotal: int
    total: int
    created_at: datetime
    eta_minutes: int | None
    eta_status: Literal["estimated", "unavailable"]
    items: list[OrderItemRead]


class OrderStatusUpdate(BaseModel):
    status: OrderStatus
