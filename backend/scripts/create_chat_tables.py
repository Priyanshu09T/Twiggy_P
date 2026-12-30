"""Create the Genie conversation table when it does not already exist."""

from app.core.database import Base, engine
from app.models import ChatConversation


def main() -> None:
    """Create chat storage without modifying an existing table."""
    Base.metadata.create_all(engine, tables=[ChatConversation.__table__])
    print("Genie chat conversation table is ready.")


if __name__ == "__main__":
    main()
