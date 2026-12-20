"""CRUD and CSV/JSONL import endpoints for datasets."""

import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import AppSettings, DbSession, resolve_page_limit
from evalforge.models.dataset import Dataset, DatasetItem
from evalforge.models.project import Project
from evalforge.schemas.common import (
    DatasetImportFormat,
    DatasetImportResponse,
    PaginatedResponse,
)
from evalforge.schemas.dataset import DatasetCreate, DatasetRead, DatasetUpdate
from evalforge.services.dataset_import import DatasetImportError, parse_dataset_import

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _get_dataset_or_404(db: Session, dataset_id: uuid.UUID) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found.",
        )
    return dataset


def _to_dataset_read(dataset: Dataset, item_count: int) -> DatasetRead:
    schema = DatasetRead.model_validate(dataset)
    return schema.model_copy(update={"item_count": item_count})


@router.post("", response_model=DatasetRead, status_code=status.HTTP_201_CREATED)
def create_dataset(payload: DatasetCreate, db: DbSession) -> DatasetRead:
    """Create a new dataset inside an existing project."""
    if db.get(Project, payload.project_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )

    dataset = Dataset(
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        metadata_=payload.metadata,
    )
    db.add(dataset)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Dataset '{payload.name}' already exists in this project.",
        ) from exc
    db.refresh(dataset)
    return _to_dataset_read(dataset, item_count=0)


@router.get("", response_model=PaginatedResponse[DatasetRead])
def list_datasets(
    db: DbSession,
    settings: AppSettings,
    project_id: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[DatasetRead]:
    """List datasets, optionally filtered by project_id."""
    page_limit = resolve_page_limit(limit, settings)

    count_stmt = select(func.count()).select_from(Dataset)
    list_stmt = select(Dataset)
    if project_id is not None:
        count_stmt = count_stmt.where(Dataset.project_id == project_id)
        list_stmt = list_stmt.where(Dataset.project_id == project_id)

    total = db.scalar(count_stmt) or 0
    datasets = db.scalars(
        list_stmt.order_by(Dataset.created_at.desc(), Dataset.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()

    item_counts: dict[uuid.UUID, int] = {}
    if datasets:
        dataset_ids = [dataset.id for dataset in datasets]
        count_rows = db.execute(
            select(DatasetItem.dataset_id, func.count(DatasetItem.id))
            .where(DatasetItem.dataset_id.in_(dataset_ids))
            .group_by(DatasetItem.dataset_id)
        ).all()
        item_counts = {dataset_id: count for dataset_id, count in count_rows}

    return PaginatedResponse(
        items=[_to_dataset_read(ds, item_counts.get(ds.id, 0)) for ds in datasets],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: uuid.UUID, db: DbSession) -> DatasetRead:
    """Fetch a single dataset with its item count."""
    dataset = _get_dataset_or_404(db, dataset_id)
    item_count = (
        db.scalar(
            select(func.count())
            .select_from(DatasetItem)
            .where(DatasetItem.dataset_id == dataset.id)
        )
        or 0
    )
    return _to_dataset_read(dataset, item_count=item_count)


@router.patch("/{dataset_id}", response_model=DatasetRead)
def update_dataset(
    dataset_id: uuid.UUID,
    payload: DatasetUpdate,
    db: DbSession,
) -> DatasetRead:
    """Partially update a dataset."""
    dataset = _get_dataset_or_404(db, dataset_id)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if field == "metadata":
            dataset.metadata_ = value
        else:
            setattr(dataset, field, value)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Dataset '{dataset.name}' already exists in this project.",
        ) from exc
    db.refresh(dataset)
    item_count = (
        db.scalar(
            select(func.count())
            .select_from(DatasetItem)
            .where(DatasetItem.dataset_id == dataset.id)
        )
        or 0
    )
    return _to_dataset_read(dataset, item_count=item_count)


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: uuid.UUID, db: DbSession) -> Response:
    """Delete a dataset and its items."""
    dataset = _get_dataset_or_404(db, dataset_id)
    db.delete(dataset)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{dataset_id}/import",
    response_model=DatasetImportResponse,
    status_code=status.HTTP_201_CREATED,
)
async def import_dataset_items(
    dataset_id: uuid.UUID,
    file: Annotated[UploadFile, File()],
    db: DbSession,
    settings: AppSettings,
    format: Annotated[DatasetImportFormat, Query()] = "auto",
) -> DatasetImportResponse:
    """Atomically import items from a CSV or JSONL file into a dataset."""
    _get_dataset_or_404(db, dataset_id)

    raw_bytes = await file.read(settings.max_import_bytes + 1)
    if len(raw_bytes) > settings.max_import_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Import file exceeds maximum allowed size of {settings.max_import_bytes} bytes."
            ),
        )

    try:
        parsed = parse_dataset_import(
            raw_bytes,
            requested_format=format,
            filename=file.filename,
            content_type=file.content_type,
        )
    except DatasetImportError as exc:
        detail: str | dict[str, object] = (
            {"message": exc.message, "errors": exc.errors} if exc.errors else exc.message
        )
        raise HTTPException(status_code=exc.status_code, detail=detail) from exc

    records = [
        DatasetItem(
            dataset_id=dataset_id,
            input=item.input,
            expected_output=item.expected_output,
            metadata_=item.metadata,
        )
        for item in parsed.items
    ]
    db.add_all(records)
    db.commit()

    return DatasetImportResponse(
        dataset_id=dataset_id,
        format=parsed.format,
        imported_count=len(records),
        skipped_blank_rows=parsed.skipped_blank_rows,
    )
