"""Dataset and DatasetItem ORM models."""

import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import ForeignKey, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from evalforge.db.base import Base, JSONType, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from evalforge.models.experiment import Experiment
    from evalforge.models.project import Project
    from evalforge.models.run import RunResult


class Dataset(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Collection of evaluation items belonging to a project."""

    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("project_id", "name", name="uq_datasets_project_id_name"),)

    project_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Column name is `metadata`; Python attr is `metadata_` (reserved on DeclarativeBase).
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONType,
        nullable=False,
        default=dict,
    )

    project: Mapped["Project"] = relationship(back_populates="datasets")
    items: Mapped[list["DatasetItem"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    experiments: Mapped[list["Experiment"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DatasetItem(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Single evaluation example within a dataset."""

    __tablename__ = "dataset_items"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    input: Mapped[Any] = mapped_column(JSONType, nullable=False)
    expected_output: Mapped[Any | None] = mapped_column(JSONType, nullable=True)
    # Column name is `metadata`; Python attr is `metadata_` (reserved on DeclarativeBase).
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONType,
        nullable=False,
        default=dict,
    )

    dataset: Mapped["Dataset"] = relationship(back_populates="items")
    run_results: Mapped[list["RunResult"]] = relationship(back_populates="dataset_item")
