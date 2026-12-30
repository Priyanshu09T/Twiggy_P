"""Validate and idempotently import the root dataset into PostgreSQL."""

from pathlib import Path

from app.core.database import Base, SessionLocal, engine
from app.services.dataset_service import import_dataset, load_dataset, record_counts

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"


def main() -> None:
    """Create tables, import source records in one transaction, and report results."""
    dataset = load_dataset(DATASET_DIR)
    for warning in dataset.warnings:
        print(f"WARNING: {warning}")
    if not dataset.warnings:
        print("Dataset validation: JSON and CSV contents match.")

    Base.metadata.create_all(engine)
    with SessionLocal.begin() as session:
        restaurant_stats, dish_stats = import_dataset(session, dataset)
        restaurant_count, dish_count = record_counts(session)

    print(
        "Restaurants: "
        f"inserted={restaurant_stats.inserted}, updated={restaurant_stats.updated}, "
        f"skipped={restaurant_stats.skipped}"
    )
    print(
        "Dishes: "
        f"inserted={dish_stats.inserted}, updated={dish_stats.updated}, "
        f"skipped={dish_stats.skipped}"
    )
    print(f"Final database counts: restaurants={restaurant_count}, dishes={dish_count}")


if __name__ == "__main__":
    main()
