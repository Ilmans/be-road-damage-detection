import logging
import threading
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import cv2
import numpy as np
from sqlalchemy import select
from ultralytics import YOLO

from app.database import SessionLocal
from app.models import AnalysisArtifact, AnalysisRun, Batch, Detection, Image
from app.storage import storage_path
from segmentation import (
    MODEL_FILE,
    MODEL_REPO,
    MODEL_REVISION,
    analyze_image,
)


logger = logging.getLogger(__name__)
MODEL_LOCK = threading.Lock()
PIPELINE_VERSION = "rdd2022-hsv-v1"
ANALYSIS_CONFIG = {
    "image_size": 640,
    "confidence_threshold": 0.1,
    "nms_iou_threshold": 0.45,
}


def model_metadata() -> dict[str, object]:
    return {
        "model_name": f"{MODEL_REPO}/{MODEL_FILE}",
        "model_version": MODEL_REVISION,
        "pipeline_version": PIPELINE_VERSION,
        "config": ANALYSIS_CONFIG,
    }


def _save_artifact(
    run_id: uuid.UUID, kind: str, image: np.ndarray
) -> tuple[str, int]:
    success, encoded = cv2.imencode(".jpg", image)
    if not success:
        raise OSError(f"Gagal mengodekan artifact {kind}.")

    storage_key = f"analyses/{run_id}/{kind}.jpg"
    output_path = storage_path(storage_key)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = encoded.tobytes()
    output_path.write_bytes(content)
    return storage_key, len(content)


def process_analysis(run_id: uuid.UUID, model: YOLO) -> None:
    created_storage_keys: list[str] = []
    try:
        with SessionLocal() as db:
            run = db.get(AnalysisRun, run_id)
            if run is None:
                logger.error("Analysis run %s tidak ditemukan.", run_id)
                return

            image_record = db.get(Image, run.image_id)
            if image_record is None:
                raise LookupError(f"Gambar untuk analysis run {run_id} tidak ditemukan.")

            source_path = storage_path(image_record.storage_key)
            run.status = "running"
            run.started_at = datetime.now(timezone.utc)
            run.error_message = None
            db.commit()

            image = cv2.imread(str(source_path))
            if image is None:
                raise OSError(f"Gambar tidak dapat dibaca: {source_path.name}")

            with MODEL_LOCK:
                detections, total_percent, overlay, annotated = analyze_image(model, image)

            overlay_key, overlay_size = _save_artifact(run_id, "overlay", overlay)
            created_storage_keys.append(overlay_key)
            detection_key, detection_size = _save_artifact(
                run_id, "detection", annotated
            )
            created_storage_keys.append(detection_key)

            run = db.get(AnalysisRun, run_id)
            if run is None:
                raise LookupError(f"Analysis run {run_id} tidak ditemukan.")

            metadata = model_metadata()
            run.model_name = str(metadata["model_name"])
            run.model_version = str(metadata["model_version"])
            run.pipeline_version = str(metadata["pipeline_version"])
            run.config = dict(metadata["config"])
            run.detection_count = len(detections)
            run.damaged_area_percent = Decimal(str(round(total_percent, 3)))
            run.overall_severity = (
                "ringan"
                if total_percent < 1
                else "sedang"
                if total_percent < 5
                else "berat"
            )
            run.status = "completed"
            run.finished_at = datetime.now(timezone.utc)

            for detection in detections:
                x_min, y_min, x_max, y_max = detection.box
                db.add(
                    Detection(
                        analysis_id=run_id,
                        class_code=detection.class_code,
                        label=detection.label,
                        confidence=(
                            Decimal(str(detection.confidence))
                            if detection.confidence is not None
                            else None
                        ),
                        source_method=(
                            "hsv" if detection.confidence is None else "model"
                        ),
                        x_min=x_min,
                        y_min=y_min,
                        x_max=x_max,
                        y_max=y_max,
                        severity=detection.severity.lower(),
                    )
                )

            db.add_all(
                [
                    AnalysisArtifact(
                        analysis_id=run_id,
                        kind="overlay",
                        storage_key=overlay_key,
                        file_size_bytes=overlay_size,
                    ),
                    AnalysisArtifact(
                        analysis_id=run_id,
                        kind="detection",
                        storage_key=detection_key,
                        file_size_bytes=detection_size,
                    ),
                ]
            )
            db.commit()
    except Exception as error:
        logger.exception("Analisis %s gagal.", run_id)
        for storage_key in created_storage_keys:
            try:
                storage_path(storage_key).unlink(missing_ok=True)
            except OSError:
                logger.exception("Gagal membersihkan artifact %s.", storage_key)

        try:
            with SessionLocal() as db:
                run = db.get(AnalysisRun, run_id)
                if run is not None:
                    run.status = "failed"
                    run.error_message = f"{type(error).__name__}: {error}"[:500]
                    run.finished_at = datetime.now(timezone.utc)
                    db.commit()
        except Exception:
            logger.exception(
                "Status gagal untuk analysis run %s tidak dapat disimpan.", run_id
            )


def process_batch(
    batch_id: uuid.UUID, run_ids: list[uuid.UUID], model: YOLO
) -> None:
    with SessionLocal() as db:
        batch = db.get(Batch, batch_id)
        if batch is None:
            logger.error("Batch %s tidak ditemukan.", batch_id)
            return
        batch.status = "processing"
        db.commit()

    for run_id in run_ids:
        process_analysis(run_id, model)

    with SessionLocal() as db:
        batch = db.get(Batch, batch_id)
        if batch is None:
            logger.error("Batch %s tidak ditemukan saat menyelesaikan proses.", batch_id)
            return
        runs = list(
            db.scalars(
                select(AnalysisRun).where(AnalysisRun.id.in_(run_ids))
            ).all()
        )
        failed_count = sum(run.status == "failed" for run in runs)
        if failed_count == len(run_ids):
            batch.status = "failed"
        elif failed_count:
            batch.status = "partial_failed"
        else:
            batch.status = "completed"
        db.commit()
