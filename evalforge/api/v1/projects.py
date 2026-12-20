"""CRUD endpoints for projects."""

import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from evalforge.api.v1.deps import AppSettings, DbSession, resolve_page_limit
from evalforge.models.project import Project
from evalforge.schemas.common import PaginatedResponse
from evalforge.schemas.comparison import ProjectThresholds
from evalforge.schemas.project import ProjectCreate, ProjectRead, ProjectUpdate

router = APIRouter(prefix="/projects", tags=["projects"])


def _get_project_or_404(db: Session, project_id: uuid.UUID) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
    return project


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, db: DbSession) -> Project:
    """Create a new project."""
    project = Project(
        name=payload.name,
        description=payload.description,
        thresholds=payload.thresholds.model_dump(mode="json"),
    )
    db.add(project)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project with name '{payload.name}' already exists.",
        ) from exc
    db.refresh(project)
    return project


@router.get("", response_model=PaginatedResponse[ProjectRead])
def list_projects(
    db: DbSession,
    settings: AppSettings,
    limit: Annotated[int | None, Query(ge=1)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PaginatedResponse[ProjectRead]:
    """List projects with pagination."""
    page_limit = resolve_page_limit(limit, settings)
    total = db.scalar(select(func.count()).select_from(Project)) or 0
    rows = db.scalars(
        select(Project)
        .order_by(Project.created_at.desc(), Project.id.asc())
        .limit(page_limit)
        .offset(offset)
    ).all()
    return PaginatedResponse(
        items=[ProjectRead.model_validate(row) for row in rows],
        total=total,
        limit=page_limit,
        offset=offset,
    )


@router.get("/{project_id}", response_model=ProjectRead)
def get_project(project_id: uuid.UUID, db: DbSession) -> Project:
    """Fetch a single project by ID."""
    return _get_project_or_404(db, project_id)


@router.patch("/{project_id}", response_model=ProjectRead)
def update_project(
    project_id: uuid.UUID,
    payload: ProjectUpdate,
    db: DbSession,
) -> Project:
    """Partially update a project."""
    project = _get_project_or_404(db, project_id)
    updates = payload.model_dump(exclude_unset=True)
    for field, value in updates.items():
        if field == "thresholds" and payload.thresholds is not None:
            project.thresholds = payload.thresholds.model_dump(mode="json")
        else:
            setattr(project, field, value)

    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project with name '{project.name}' already exists.",
        ) from exc
    db.refresh(project)
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: uuid.UUID, db: DbSession) -> Response:
    """Delete a project and all cascaded child resources."""
    project = _get_project_or_404(db, project_id)
    db.delete(project)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{project_id}/thresholds", response_model=ProjectThresholds)
def get_project_thresholds(project_id: uuid.UUID, db: DbSession) -> ProjectThresholds:
    """Fetch configurable pass/fail regression thresholds for a project."""
    project = _get_project_or_404(db, project_id)
    return ProjectThresholds.model_validate(project.thresholds or {})


@router.put("/{project_id}/thresholds", response_model=ProjectThresholds)
def update_project_thresholds(
    project_id: uuid.UUID,
    payload: ProjectThresholds,
    db: DbSession,
) -> ProjectThresholds:
    """Replace configurable pass/fail regression thresholds for a project."""
    project = _get_project_or_404(db, project_id)
    project.thresholds = payload.model_dump(mode="json")
    db.commit()
    db.refresh(project)
    return ProjectThresholds.model_validate(project.thresholds or {})
