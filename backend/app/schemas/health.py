"""Health check response schema."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Application and database readiness result."""

    status: str
    database: str
