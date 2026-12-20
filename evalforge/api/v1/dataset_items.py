"""CRUD endpoints for dataset items."""

import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import AppSettings, DbSession, resolve_page_limit
from evalforge.models.dataset import Dataset, DatasetItem
from evalforge.schemas.common import PaginatedResponse
from evalforge.schemas.dataset import DatasetItemCreate, DatasetItemRead, DatasetItemUpdate

router = APIRouter(prefix="/datasets/{dataset_id}/items", tags=["dataset-items"])


def _ensure_dataset_exists(db: Session, dataset_id: uuid.UUID) -> None:
    if db.get(Dataset, dataset_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )


def _get_item_or_404(
    db: Session,
    dataset_id: uuid.UUID,
    item_id: uuid.UUID,
) -> DatasetItem:
    item = db.scalar(
        select(DatasetItem).where(
            DatasetItem.id == item_id,
            DatasetItem.dataset_id == dataset_id,
        )
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset item not found.",
        )
    return item


@router.post("", response_model=DatasetItemRead, status_code=status.HTTP_201_CREATED)
def create_dataset_item(
    dataset_id: uuid.UUID,
    payload: DatasetItemCreate,
    db: DbSession,
) -> DatasetItem:
    """Create a single item in a dataset."""
    _ensure_dataset_exists(db, dataset_id)
    item = DatasetItem(
        dataset_id=dataset_id,
        input=payload.input,
        expected_output=payload.expected_output,
        metadata_=payload.metadata,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@router.get("", response_model=PaginatedResponse[DatasetItemRead])
def list_dataset_items(
    dataset_id: uuid.UUID,
    db: DbSession,
    settings: AppSettings,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[DatasetItemRead]:
    """List items in a dataset with pagination."""
    _ensure_dataset_exists(db, dataset_id)
    page_limit = resolve_page_limit(limit, settings)

    total = (
        db.scalar(
            select(func.count())
            .select_from(DatasetItem)
            .where(DatasetItem.dataset_id == dataset_id)
        )
        or 0
    )
    rows = db.scalars(
        select(DatasetItem)
        .where(DatasetItem.dataset_id == dataset_id)
        .order_by(DatasetItem.created_at.asc(), DatasetItem.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()
    return PaginatedResponse(
        items=[DatasetItemRead.model_validate(row) for row in rows],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.get("/{item_id}", response_model=DatasetItemRead)
def get_dataset_item(
    dataset_id: uuid.UUID,
    item_id: uuid.UUID,
    db: DbSession,
) -> DatasetItem:
    """Fetch a single item belonging to a dataset."""
    return _get_item_or_404(db, dataset_id, item_id)


@router.patch("/{item_id}", response_model=DatasetItemRead)
def update_dataset_item(
    dataset_id: uuid.UUID,
    item_id: uuid.UUID,
    payload: DatasetItemUpdate,
    db: DbSession,
) -> DatasetItem:
    """Partially update a dataset item."""
    item = _get_item_or_404(db, dataset_id, item_id)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if field == "metadata":
            item.metadata_ = value
        else:
            setattr(item, field, value)

    db.commit()
    db.refresh(item)
    return item


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset_item(
    dataset_id: uuid.UUID,
    item_id: uuid.UUID,
    db: DbSession,
) -> Response:
    """Delete a single item from a dataset."""
    item = _get_item_or_404(db, dataset_id, item_id)
    db.delete(item)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
