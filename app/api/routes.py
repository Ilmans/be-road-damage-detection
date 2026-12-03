import hashlib
import logging
import mimetypes
import uuid
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.exc import SQLAlchemyError
from ultralytics import YOLO

from app.analysis import model_metadata, process_analysis, process_batch
from app.database import get_db
from app.models import AnalysisRun, Batch, Image
from app.schemas import (
    AnalysisDetail,
    AnalysisOverview,
    ArtifactResponse,
    BatchResponse,
    DetectionResponse,
    ImageDetail,
    ImageSummary,
)
from app.storage import remove_storage_file, storage_path


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
MAX_BATCH_SIZE_BYTES = 100 * 1024 * 1024
MAX_BATCH_FILES = 20
MAX_IMAGE_PIXELS = 40_000_000


def _public_file_url(request: Request, storage_key: str) -> str:
    encoded_key = quote(storage_key, safe="/")
    return f"{str(request.base_url).rstrip('/')}/storage/{encoded_key}"


def _analysis_overview(run: AnalysisRun | None) -> AnalysisOverview | None:
    if run is None:
        return None
    return AnalysisOverview(
        id=run.id,
        run_number=run.run_number,
        status=run.status,
        detection_count=run.detection_count,
        damaged_area_percent=run.damaged_area_percent,
        overall_severity=run.overall_severity,
        error_message=run.error_message,
        created_at=run.created_at,
        finished_at=run.finished_at,
    )


def _image_summary(
    image: Image, request: Request, latest_run: AnalysisRun | None
) -> ImageSummary:
    return ImageSummary(
        id=image.id,
        batch_id=image.batch_id,
        original_name=image.original_name,
        content_type=image.content_type,
        width=image.width,
        height=image.height,
        uploaded_at=image.uploaded_at,
        image_url=_public_file_url(request, image.storage_key),
        latest_analysis=_analysis_overview(latest_run),
    )


def _latest_runs(
    db: Session, images: list[Image]
) -> dict[uuid.UUID, AnalysisRun]:
    if not images:
        return {}
    image_ids = [image.id for image in images]
    runs = db.scalars(
        select(AnalysisRun)
        .where(AnalysisRun.image_id.in_(image_ids))
        .order_by(AnalysisRun.image_id, AnalysisRun.run_number.desc())
    ).all()
    latest: dict[uuid.UUID, AnalysisRun] = {}
    for run in runs:
        latest.setdefault(run.image_id, run)
    return latest


def _analysis_detail(run: AnalysisRun, request: Request) -> AnalysisDetail:
    overview = _analysis_overview(run)
    if overview is None:
        raise RuntimeError("Analysis run tidak memiliki ringkasan.")
    return AnalysisDetail(
        **overview.model_dump(),
        detections=[
            DetectionResponse(
                id=detection.id,
                class_code=detection.class_code,
                label=detection.label,
                confidence=detection.confidence,
                source_method=detection.source_method,
                x_min=detection.x_min,
                y_min=detection.y_min,
                x_max=detection.x_max,
                y_max=detection.y_max,
                severity=detection.severity,
            )
            for detection in run.detections
        ],
        artifacts=[
            ArtifactResponse(
                kind=artifact.kind,
                url=_public_file_url(request, artifact.storage_key),
                content_type=artifact.content_type,
                file_size_bytes=artifact.file_size_bytes,
            )
            for artifact in run.artifacts
        ],
    )


def _image_detail(
    image: Image, request: Request, runs: list[AnalysisRun]
) -> ImageDetail:
    latest_run = runs[0] if runs else None
    summary = _image_summary(image, request, latest_run)
    return ImageDetail(
        **summary.model_dump(),
        analyses=[_analysis_detail(run, request) for run in runs],
    )


def _safe_original_name(filename: str | None) -> str:
    name = (filename or "gambar").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return name or "gambar"


def _decode_upload(content: bytes, filename: str) -> tuple[np.ndarray, str]:
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Format {extension or 'tanpa ekstensi'} tidak didukung.",
        )
    try:
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.") from error
    if image is None:
        raise HTTPException(status_code=400, detail="File bukan gambar yang valid.")
    height, width = image.shape[:2]
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Resolusi gambar terlalu besar.")
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return image, content_type


@router.get("/health")
def health(request: Request, db: Session = Depends(get_db)) -> dict[str, str]:
    if getattr(request.app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model deteksi belum siap.")
    try:
        db.execute(select(1))
    except SQLAlchemyError as error:
        logger.exception("Pemeriksaan koneksi database gagal.")
        raise HTTPException(status_code=503, detail="Database tidak tersedia.") from error
    return {"status": "ok"}


@router.post("/batches", response_model=BatchResponse, status_code=202)
async def create_batch(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> BatchResponse:
    if not files:
        raise HTTPException(status_code=400, detail="Pilih setidaknya satu gambar.")
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Maksimal {MAX_BATCH_FILES} gambar per batch.",
        )

    prepared: list[tuple[str, bytes, np.ndarray, str]] = []
    total_size = 0
    for upload in files:
        original_name = _safe_original_name(upload.filename)
        content = await upload.read(MAX_FILE_SIZE_BYTES + 1)
        await upload.close()
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{original_name} melebihi batas 10 MB.",
            )
        total_size += len(content)
        if total_size > MAX_BATCH_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="Total batch melebihi 100 MB.")
        decoded, content_type = _decode_upload(content, original_name)
        prepared.append((original_name, content, decoded, content_type))

    batch_id = uuid.uuid4()
    batch = Batch(id=batch_id, status="queued")
    run_ids: list[uuid.UUID] = []
    written_keys: list[str] = []
    metadata = model_metadata()

    try:
        db.add(batch)
        for original_name, content, decoded, content_type in prepared:
            image_id = uuid.uuid4()
            extension = Path(original_name).suffix.lower()
            storage_key = f"originals/{image_id}{extension}"
            output_path = storage_path(storage_key)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(content)
            written_keys.append(storage_key)

            height, width = decoded.shape[:2]
            image = Image(
                id=image_id,
                batch_id=batch_id,
                original_name=original_name,
                storage_key=storage_key,
                content_type=content_type,
                file_size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
                width=width,
                height=height,
            )
            run_id = uuid.uuid4()
            run_ids.append(run_id)
            db.add(image)
            db.add(
                AnalysisRun(
                    id=run_id,
                    image_id=image_id,
                    run_number=1,
                    status="queued",
                    **metadata,
                )
            )
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Gagal menyimpan batch %s.", batch_id)
        for storage_key in written_keys:
            try:
                remove_storage_file(storage_key)
            except OSError:
                logger.exception("Gagal membersihkan file %s.", storage_key)
        raise

    background_tasks.add_task(
        process_batch, batch_id, run_ids, request.app.state.model
    )
    images = list(
        db.scalars(
            select(Image)
            .where(Image.batch_id == batch_id)
            .order_by(Image.uploaded_at, Image.id)
        ).all()
    )
    return BatchResponse(
        id=batch.id,
        status=batch.status,
        created_at=batch.created_at,
        images=[
            _image_summary(image, request, None)
            for image in images
        ],
    )


@router.get("/batches/{batch_id}", response_model=BatchResponse)
def get_batch(
    batch_id: uuid.UUID,
    request: Request,
    db: Session = Depends(get_db),
) -> BatchResponse:
    batch = db.get(Batch, batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch tidak ditemukan.")
    images = list(
        db.scalars(
            select(Image)
            .where(Image.batch_id == batch_id)
            .order_by(Image.uploaded_at, Image.id)
        ).all()
    )
    latest_runs = _latest_runs(db, images)
    return BatchResponse(
        id=batch.id,
        status=batch.status,
        created_at=batch.created_at,
        images=[
            _image_summary(image, request, latest_runs.get(image.id))
            for image in images
        ],
    )


@router.get("/images", response_model=list[ImageSummary])
def list_images(
    request: Request,
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db),
) -> list[ImageSummary]:
    if skip < 0:
        raise HTTPException(status_code=400, detail="skip tidak boleh negatif.")
    if not 1 <= limit <= 100:
        raise HTTPException(status_code=400, detail="limit harus antara 1 dan 100.")
    images = list(
        db.scalars(
            select(Image)
            .order_by(Image.uploaded_at.desc())
            .offset(skip)
            .limit(limit)
        ).all()
    )
    latest_runs = _latest_runs(db, images)
    return [
        _image_summary(image, request, latest_runs.get(image.id))
        for image in images
    ]


@router.get("/images/{image_id}", response_model=ImageDetail)
def get_image(
    image_id: uuid.UUID,
    request: Request,
    db: Session = Depends(get_db),
) -> ImageDetail:
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Gambar tidak ditemukan.")
    runs = list(
        db.scalars(
            select(AnalysisRun)
            .where(AnalysisRun.image_id == image_id)
            .options(
                selectinload(AnalysisRun.detections),
                selectinload(AnalysisRun.artifacts),
            )
            .order_by(AnalysisRun.run_number.desc())
        ).all()
    )
    return _image_detail(image, request, runs)


@router.post(
    "/images/{image_id}/analyses",
    response_model=AnalysisOverview,
    status_code=202,
)
def reanalyze_image(
    image_id: uuid.UUID,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> AnalysisOverview:
    image = db.scalar(
        select(Image).where(Image.id == image_id).with_for_update()
    )
    if image is None:
        raise HTTPException(status_code=404, detail="Gambar tidak ditemukan.")
    latest_run_number = db.scalar(
        select(func.max(AnalysisRun.run_number)).where(
            AnalysisRun.image_id == image_id
        )
    )
    metadata = model_metadata()
    run = AnalysisRun(
        id=uuid.uuid4(),
        image_id=image_id,
        run_number=(latest_run_number or 0) + 1,
        status="queued",
        **metadata,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    background_tasks.add_task(
        process_analysis, run.id, request.app.state.model
    )
    overview = _analysis_overview(run)
    if overview is None:
        raise RuntimeError("Analysis run tidak dapat dibuat.")
    return overview
