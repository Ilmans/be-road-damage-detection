from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class DetectionResponse(BaseModel):
    id: UUID
    class_code: str
    label: str
    confidence: float | None
    source_method: str
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    severity: str


class ArtifactResponse(BaseModel):
    kind: Literal["overlay", "detection"]
    url: str
    content_type: str
    file_size_bytes: int | None


class AnalysisOverview(BaseModel):
    id: UUID
    run_number: int
    status: str
    detection_count: int
    damaged_area_percent: float | None
    overall_severity: str | None
    error_message: str | None
    created_at: datetime
    finished_at: datetime | None


class AnalysisDetail(AnalysisOverview):
    detections: list[DetectionResponse]
    artifacts: list[ArtifactResponse]


class ImageSummary(BaseModel):
    id: UUID
    batch_id: UUID
    original_name: str
    content_type: str
    width: int
    height: int
    uploaded_at: datetime
    image_url: str
    latest_analysis: AnalysisOverview | None


class BatchResponse(BaseModel):
    id: UUID
    status: str
    created_at: datetime
    images: list[ImageSummary]


class ImageDetail(ImageSummary):
    analyses: list[AnalysisDetail]
