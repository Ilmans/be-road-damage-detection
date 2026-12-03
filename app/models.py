import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Batch(Base):
    __tablename__ = "batches"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'processing', 'completed', 'partial_failed', 'failed')"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="queued")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    images: Mapped[list["Image"]] = relationship(
        back_populates="batch", cascade="all, delete-orphan"
    )


class Image(Base):
    __tablename__ = "images"
    __table_args__ = (
        CheckConstraint("file_size_bytes > 0"),
        CheckConstraint("width > 0"),
        CheckConstraint("height > 0"),
        Index("idx_images_batch_uploaded", "batch_id", "uploaded_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    batch_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("batches.id", ondelete="CASCADE"), nullable=False
    )
    original_name: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64))
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    batch: Mapped[Batch] = relationship(back_populates="images")
    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"
    __table_args__ = (
        CheckConstraint("run_number > 0"),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'failed')"
        ),
        CheckConstraint(
            "damaged_area_percent IS NULL OR "
            "(damaged_area_percent >= 0 AND damaged_area_percent <= 100)"
        ),
        CheckConstraint(
            "overall_severity IS NULL OR "
            "overall_severity IN ('ringan', 'sedang', 'berat')"
        ),
        CheckConstraint("detection_count >= 0"),
        UniqueConstraint("image_id", "run_number"),
        Index("idx_analysis_runs_image_created", "image_id", "created_at"),
        Index("idx_analysis_runs_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    run_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default="queued")
    model_name: Mapped[str | None] = mapped_column(Text)
    model_version: Mapped[str | None] = mapped_column(Text)
    pipeline_version: Mapped[str | None] = mapped_column(Text)
    config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    detection_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    damaged_area_percent: Mapped[Decimal | None] = mapped_column(Numeric(6, 3))
    overall_severity: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    image: Mapped[Image] = relationship(back_populates="analysis_runs")
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="analysis_run", cascade="all, delete-orphan"
    )
    artifacts: Mapped[list["AnalysisArtifact"]] = relationship(
        back_populates="analysis_run", cascade="all, delete-orphan"
    )


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint("class_code IN ('D00', 'D10', 'D20', 'D40')"),
        CheckConstraint("confidence IS NULL OR (confidence >= 0 AND confidence <= 1)"),
        CheckConstraint("source_method IN ('model', 'hsv')"),
        CheckConstraint("x_min >= 0"),
        CheckConstraint("y_min >= 0"),
        CheckConstraint("x_max > x_min"),
        CheckConstraint("y_max > y_min"),
        CheckConstraint("severity IN ('ringan', 'sedang', 'berat')"),
        Index("idx_detections_analysis", "analysis_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    class_code: Mapped[str] = mapped_column(Text, nullable=False)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(5, 4))
    source_method: Mapped[str] = mapped_column(Text, nullable=False)
    x_min: Mapped[int] = mapped_column(Integer, nullable=False)
    y_min: Mapped[int] = mapped_column(Integer, nullable=False)
    x_max: Mapped[int] = mapped_column(Integer, nullable=False)
    y_max: Mapped[int] = mapped_column(Integer, nullable=False)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="detections")


class AnalysisArtifact(Base):
    __tablename__ = "analysis_artifacts"
    __table_args__ = (
        CheckConstraint("kind IN ('overlay', 'detection')"),
        CheckConstraint("file_size_bytes IS NULL OR file_size_bytes > 0"),
        UniqueConstraint("analysis_id", "kind"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[str] = mapped_column(
        Text, nullable=False, server_default="image/jpeg"
    )
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    analysis_run: Mapped[AnalysisRun] = relationship(back_populates="artifacts")
