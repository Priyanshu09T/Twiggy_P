"""Create only the new commerce tables without touching seeded source tables."""

from app.core.database import Base, engine
from app.models import Cart, CartItem, Order, OrderConfirmation, OrderItem, User, UserProfile

COMMERCE_TABLES = [
    User.__table__,
    UserProfile.__table__,
    Cart.__table__,
    CartItem.__table__,
    Order.__table__,
    OrderItem.__table__,
    OrderConfirmation.__table__,
]


def main() -> None:
    """Create missing commerce tables; existing tables and rows remain untouched."""
    Base.metadata.create_all(engine, tables=COMMERCE_TABLES)
    print("Commerce tables are present; existing restaurant and dish records were not modified.")


if __name__ == "__main__":
    main()
