"""Dataset validation, JSON/CSV comparison, and idempotent imports."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Dish, Restaurant


class RestaurantInput(BaseModel):
    """Validated restaurant input record."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    city: str
    cuisine: str
    description: str
    lat: float
    lng: float
    rating: float = Field(ge=0, le=5)
    open_hours: str
    is_open: bool
    price_band: int = Field(ge=1, le=4)


class DishInput(BaseModel):
    """Validated dish input record; spice level zero is valid source data."""

    model_config = ConfigDict(extra="forbid")

    id: str
    restaurant_id: str
    name: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int = Field(ge=0, le=5)
    allergens: list[str]
    price: int = Field(ge=0)
    prep_minutes: int = Field(ge=0)
    rating: float = Field(ge=0, le=5)


@dataclass(frozen=True)
class Dataset:
    """Validated source records and any JSON/CSV comparison warnings."""

    restaurants: list[dict[str, object]]
    dishes: list[dict[str, object]]
    warnings: list[str]


@dataclass(frozen=True)
class ImportStats:
    """Insert, update, and unchanged-record counts."""

    inserted: int
    updated: int
    skipped: int


class DatasetValidationError(ValueError):
    """Raised when primary JSON dataset records are invalid."""


def _read_json_records(path: Path, model: type[BaseModel]) -> list[dict[str, object]]:
    try:
        raw_records = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Could not read valid JSON from {path}: {exc}") from exc
    if not isinstance(raw_records, list):
        raise DatasetValidationError(f"{path} must contain a JSON array")

    records: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(raw_records):
        try:
            validated = model.model_validate(record)
        except ValidationError as exc:
            raise DatasetValidationError(
                f"Invalid record {index + 1} in {path}: {exc}"
            ) from exc
        data = validated.model_dump()
        record_id = str(data["id"])
        if record_id in seen_ids:
            raise DatasetValidationError(f"Duplicate ID {record_id!r} in {path}")
        seen_ids.add(record_id)
        records.append(data)
    return records


def _csv_record(row: dict[str, str], model: type[BaseModel]) -> dict[str, object]:
    values: dict[str, object] = dict(row)
    if "allergens" in values:
        raw_allergens = str(values["allergens"] or "")
        values["allergens"] = [value for value in raw_allergens.split(";") if value]
    return model.model_validate(values).model_dump()


def _compare_csv(
    path: Path,
    json_records: list[dict[str, object]],
    model: type[BaseModel],
) -> list[str]:
    warnings: list[str] = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            csv_records: dict[str, dict[str, object]] = {}
            for line_number, row in enumerate(reader, start=2):
                try:
                    record = _csv_record(row, model)
                except ValidationError as exc:
                    warnings.append(f"{path.name}:{line_number} is invalid: {exc}")
                    continue
                record_id = str(record["id"])
                if record_id in csv_records:
                    warnings.append(f"{path.name}:{line_number} duplicates ID {record_id!r}")
                    continue
                csv_records[record_id] = record
    except OSError as exc:
        return [f"Could not read {path.name} for comparison: {exc}"]

    json_by_id = {str(record["id"]): record for record in json_records}
    for record_id in sorted(json_by_id.keys() - csv_records.keys()):
        warnings.append(f"{path.name} is missing JSON record {record_id}")
    for record_id in sorted(csv_records.keys() - json_by_id.keys()):
        warnings.append(f"{path.name} contains extra record {record_id}")
    for record_id in sorted(json_by_id.keys() & csv_records.keys()):
        for field, json_value in json_by_id[record_id].items():
            csv_value = csv_records[record_id].get(field)
            if json_value != csv_value:
                warnings.append(
                    f"{path.name} differs from JSON for {record_id}.{field}: "
                    f"JSON={json_value!r}, CSV={csv_value!r}"
                )
    return warnings


def load_dataset(dataset_dir: Path) -> Dataset:
    """Validate JSON records, references, and CSV parity before database writes."""
    restaurants = _read_json_records(dataset_dir / "restaurants.json", RestaurantInput)
    dishes = _read_json_records(dataset_dir / "dishes.json", DishInput)

    restaurant_ids = {str(record["id"]) for record in restaurants}
    missing_restaurants = sorted(
        {str(record["restaurant_id"]) for record in dishes} - restaurant_ids
    )
    if missing_restaurants:
        raise DatasetValidationError(
            "Dish references unknown restaurants: " + ", ".join(missing_restaurants)
        )

    warnings = _compare_csv(dataset_dir / "restaurants.csv", restaurants, RestaurantInput)
    warnings.extend(_compare_csv(dataset_dir / "dishes.csv", dishes, DishInput))
    return Dataset(restaurants=restaurants, dishes=dishes, warnings=warnings)


def _values_match(model: Restaurant | Dish, values: dict[str, object]) -> bool:
    return all(getattr(model, key) == value for key, value in values.items())


def _upsert_records(
    session: Session,
    model: type[Restaurant] | type[Dish],
    records: list[dict[str, object]],
) -> ImportStats:
    ids = [str(record["id"]) for record in records]
    existing = {
        item.id: item
        for item in session.scalars(select(model).where(model.id.in_(ids)))
    }

    inserted = updated = skipped = 0
    for record in records:
        record_id = str(record["id"])
        current = existing.get(record_id)
        if current is None:
            session.add(model(**record))
            inserted += 1
        elif _values_match(current, record):
            skipped += 1
        else:
            for key, value in record.items():
                setattr(current, key, value)
            updated += 1
    session.flush()
    return ImportStats(inserted=inserted, updated=updated, skipped=skipped)


def import_dataset(session: Session, dataset: Dataset) -> tuple[ImportStats, ImportStats]:
    """Upsert validated records and verify all persisted dish references."""
    restaurant_stats = _upsert_records(session, Restaurant, dataset.restaurants)
    dish_stats = _upsert_records(session, Dish, dataset.dishes)

    missing_reference_count = session.scalar(
        select(func.count())
        .select_from(Dish)
        .outerjoin(Restaurant, Dish.restaurant_id == Restaurant.id)
        .where(Restaurant.id.is_(None))
    )
    if missing_reference_count:
        raise DatasetValidationError(
            f"{missing_reference_count} imported dishes reference missing restaurants"
        )
    return restaurant_stats, dish_stats


def record_counts(session: Session) -> tuple[int, int]:
    """Return the persisted restaurant and dish counts."""
    restaurants = session.scalar(select(func.count()).select_from(Restaurant)) or 0
    dishes = session.scalar(select(func.count()).select_from(Dish)) or 0
    return restaurants, dishes
