import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
DUMMY_DIR = BACKEND_DIR / "dummy"
DATASET_DIR = BACKEND_DIR / "dataset"
INPUT_DIR = DUMMY_DIR if DUMMY_DIR.is_dir() else DATASET_DIR
OUTPUT_DIR = BACKEND_DIR / "hasil"

# RDD2022 YOLOv8s checkpoint; upstream model is licensed CC BY 4.0.
MODEL_REPO = "SreekarAditya/yolo-rdd2022-benchmark"
MODEL_REVISION = "6bec4bbcf77738e69aa96419bf324c2b9357519c"
MODEL_FILE = "yolo-rdd2022-benchmark/yolov8s_seed0_best.pt"
MODEL_SHA256 = "565aae6915e34e4f7f4c44dac0bdcf9fff21b83c4adc74cc97ca09cc31882ce8"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GENERATED_PREFIXES = ("final_", "overlay_", "detection_", "road_roi", "roi_mask")
CONFIDENCE_THRESHOLD = 0.10
NMS_IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640

CLASS_LABELS = {
    "d00": ("D00", "Retak memanjang"),
    "d10": ("D10", "Retak melintang"),
    "d20": ("D20", "Retak kulit buaya"),
    "d40": ("D40", "Lubang"),
    "longitudinal_crack": ("D00", "Retak memanjang"),
    "transverse_crack": ("D10", "Retak melintang"),
    "alligator_crack": ("D20", "Retak kulit buaya"),
    "pothole": ("D40", "Lubang"),
}

CLASS_COLORS = {
    "d00": (0, 200, 255),
    "d10": (255, 180, 0),
    "d20": (0, 140, 255),
    "d40": (0, 0, 255),
}


@dataclass(frozen=True, slots=True)
class DamageDetection:
    box: tuple[int, int, int, int]
    class_code: str
    label: str
    confidence: float | None
    severity: str


# 1. Model deteksi
def load_model() -> YOLO:
    model_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILE,
            revision=MODEL_REVISION,
        )
    )
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"Hash checkpoint tidak cocok: {model_path}")
    return YOLO(str(model_path), task="detect")


def build_road_roi(image_shape: tuple[int, ...]) -> np.ndarray:
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.array(
        [
            (int(width * 0.18), int(height * 0.42)),
            (int(width * 0.82), int(height * 0.42)),
            (width - 1, height - 1),
            (0, height - 1),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [polygon], 255)
    return mask


def clip_box(
    coordinates: np.ndarray, image_shape: tuple[int, ...]
) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    x1, y1, x2, y2 = (int(value) for value in np.rint(coordinates))
    return (
        max(0, min(x1, width - 1)),
        max(0, min(y1, height - 1)),
        max(0, min(x2, width - 1)),
        max(0, min(y2, height - 1)),
    )


# 2. Klasifikasi jenis kerusakan dan estimasi keparahan
def severity_from_percent(area_percent: float) -> str:
    if area_percent < 1:
        return "Ringan"
    if area_percent < 5:
        return "Sedang"
    return "Berat"


def box_area_percent(
    box: tuple[int, int, int, int], roi_mask: np.ndarray
) -> float:
    x1, y1, x2, y2 = box
    roi_area = cv2.countNonZero(roi_mask)
    if roi_area == 0 or x2 <= x1 or y2 <= y1:
        return 0.0
    box_area = cv2.countNonZero(roi_mask[y1 : y2 + 1, x1 : x2 + 1])
    return box_area / roi_area * 100


def intersection_over_smaller_box(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    if not first_area or not second_area:
        return 0.0
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height / min(first_area, second_area)


def detect_wet_potholes(
    image: np.ndarray, roi_mask: np.ndarray
) -> list[DamageDetection]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidates = cv2.inRange(
        hsv,
        np.array((5, 25, 130), dtype=np.uint8),
        np.array((38, 180, 255), dtype=np.uint8),
    )
    candidates = cv2.bitwise_and(candidates, roi_mask)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, close_kernel)
    candidates = cv2.bitwise_and(candidates, roi_mask)
    contours, _ = cv2.findContours(
        candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    minimum_area = max(1200, round(image.shape[0] * image.shape[1] * 0.005))
    detections = []
    for contour in contours:
        if cv2.contourArea(contour) < minimum_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        box = (x, y, x + width, y + height)
        detections.append(
            DamageDetection(
                box=box,
                class_code="D40",
                label="Lubang",
                confidence=None,
                severity=severity_from_percent(box_area_percent(box, roi_mask)),
            )
        )
    return detections


def merge_wet_pothole_detections(
    image: np.ndarray,
    roi_mask: np.ndarray,
    detections: list[DamageDetection],
) -> list[DamageDetection]:
    merged = list(detections)
    for wet_pothole in detect_wet_potholes(image, roi_mask):
        matching_index = next(
            (
                index
                for index, detection in enumerate(merged)
                if detection.class_code == "D40"
                and intersection_over_smaller_box(detection.box, wet_pothole.box)
                >= 0.4
            ),
            None,
        )
        if matching_index is None:
            merged.append(wet_pothole)
            continue

        model_detection = merged[matching_index]
        x1, y1, x2, y2 = model_detection.box
        wx1, wy1, wx2, wy2 = wet_pothole.box
        combined_box = (min(x1, wx1), min(y1, wy1), max(x2, wx2), max(y2, wy2))
        merged[matching_index] = DamageDetection(
            box=combined_box,
            class_code=model_detection.class_code,
            label=model_detection.label,
            confidence=model_detection.confidence,
            severity=severity_from_percent(box_area_percent(combined_box, roi_mask)),
        )
    return merged


def predict_damages(
    model: YOLO, image: np.ndarray, roi_mask: np.ndarray
) -> tuple[list[DamageDetection], float]:
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=NMS_IOU_THRESHOLD,
        verbose=False,
    )
    if not results:
        raise RuntimeError("Model tidak mengembalikan hasil prediksi.")

    result = results[0]
    detections: list[DamageDetection] = []
    if result.boxes is not None:
        for prediction in result.boxes:
            class_id = int(prediction.cls.item())
            class_name = str(result.names[class_id]).strip().lower()
            class_info = CLASS_LABELS.get(class_name)
            if class_info is None:
                raise ValueError(f"Kelas model tidak dikenal: {class_name}")
            class_code, label = class_info

            box = clip_box(prediction.xyxy[0].cpu().numpy(), image.shape)
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                continue

            area_percent = box_area_percent(box, roi_mask)
            detections.append(
                DamageDetection(
                    box=box,
                    class_code=class_code,
                    label=label,
                    confidence=float(prediction.conf.item()),
                    severity=severity_from_percent(area_percent),
                )
            )

    detections = merge_wet_pothole_detections(image, roi_mask, detections)
    coverage_mask = np.zeros(roi_mask.shape, dtype=np.uint8)
    for detection in detections:
        cv2.rectangle(
            coverage_mask, detection.box[:2], detection.box[2:], 255, cv2.FILLED
        )

    roi_area = cv2.countNonZero(roi_mask)
    covered_road_area = cv2.countNonZero(cv2.bitwise_and(coverage_mask, roi_mask))
    total_percent = covered_road_area / roi_area * 100 if roi_area else 0.0
    detections.sort(key=lambda detection: detection.box[1])
    return detections, total_percent


# 3. Visualisasi
def create_overlay(image: np.ndarray, detections: list[DamageDetection]) -> np.ndarray:
    tint = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = CLASS_COLORS.get(detection.class_code.lower(), (0, 0, 255))
        cv2.rectangle(tint, (x1, y1), (x2, y2), color, cv2.FILLED)
    return cv2.addWeighted(image, 0.78, tint, 0.22, 0)


def find_label_position(
    box: tuple[int, int, int, int],
    label_size: tuple[int, int],
    image_shape: tuple[int, ...],
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    x1, y1, x2, y2 = box
    text_width, text_height = label_size
    image_height, image_width = image_shape[:2]
    label_width = min(text_width + 8, image_width)
    label_height = text_height + 8
    options = [
        (x1, y1 - label_height - 2),
        (x1, y2 + 2),
        (x2 - label_width, y1 - label_height - 2),
        (x1 - label_width, y1 - label_height - 2),
    ]

    for x, y in options:
        x = min(max(x, 0), max(0, image_width - label_width))
        if y < 42 or y + label_height >= image_height:
            continue
        candidate = (x, y, x + label_width, y + label_height)
        if not any(
            candidate[0] < other[2]
            and candidate[2] > other[0]
            and candidate[1] < other[3]
            and candidate[3] > other[1]
            for other in occupied
        ):
            return x, y
    return 0, min(42, max(0, image_height - label_height))


def create_detection_image(
    image: np.ndarray,
    detections: list[DamageDetection],
    total_percent: float,
) -> np.ndarray:
    annotated = image.copy()
    occupied_labels: list[tuple[int, int, int, int]] = []
    image_height, image_width = annotated.shape[:2]

    for detection in detections:
        x1, y1, x2, y2 = detection.box
        color = CLASS_COLORS.get(detection.class_code.lower(), (0, 0, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        confidence_label = (
            f"{detection.confidence:.0%}"
            if detection.confidence is not None
            else "HSV"
        )
        text = f"{detection.label} - {detection.severity} {confidence_label}"
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        label_x, label_y = find_label_position(
            detection.box,
            (text_width, text_height),
            annotated.shape,
            occupied_labels,
        )
        label_width = min(text_width + 8, image_width)
        label_height = text_height + 8
        occupied_labels.append(
            (label_x, label_y, label_x + label_width, label_y + label_height)
        )
        cv2.rectangle(
            annotated,
            (label_x, label_y),
            (label_x + label_width, label_y + label_height),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            text,
            (label_x + 4, label_y + text_height + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    severity = severity_from_percent(total_percent)
    summary = (
        f"Keparahan estimasi: {severity} "
        f"({total_percent:.2f}% area ROI) | Deteksi: {len(detections)}"
    )
    cv2.rectangle(annotated, (0, 0), (image_width, 38), (0, 0, 0), cv2.FILLED)
    cv2.putText(
        annotated,
        summary,
        (10, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def analyze_image(
    model: YOLO, image: np.ndarray
) -> tuple[list[DamageDetection], float, np.ndarray, np.ndarray]:
    if image.size == 0:
        raise ValueError("Gambar kosong.")

    roi_mask = build_road_roi(image.shape)
    detections, total_percent = predict_damages(model, image, roi_mask)
    return (
        detections,
        total_percent,
        create_overlay(image, detections),
        create_detection_image(image, detections, total_percent),
    )


# 4. Akuisisi dan penyimpanan
def process_image(model: YOLO, image_path: Path) -> tuple[Path, Path]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise OSError(f"Gambar tidak dapat dibaca: {image_path}")

    detections, total_percent, overlay, detection_image = analyze_image(model, image)

    overlay_path = OUTPUT_DIR / f"overlay_{image_path.name}"
    detection_path = OUTPUT_DIR / f"detection_{image_path.name}"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for output, path in ((overlay, overlay_path), (detection_image, detection_path)):
        if not cv2.imwrite(str(path), output):
            raise OSError(f"Gagal menyimpan gambar: {path}")

    print(
        f"{image_path.name}: {len(detections)} deteksi, "
        f"{severity_from_percent(total_percent)} ({total_percent:.2f}%)"
    )
    return overlay_path, detection_path


def list_input_images() -> list[Path]:
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {INPUT_DIR}")
    return sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not path.stem.startswith(GENERATED_PREFIXES)
    )


def main() -> None:
    image_paths = list_input_images()
    if not image_paths:
        raise FileNotFoundError(f"Tidak ada gambar untuk diproses di: {INPUT_DIR}")

    model = load_model()
    print(f"Memproses {len(image_paths)} gambar dari {INPUT_DIR}")
    for image_path in image_paths:
        process_image(model, image_path)


if __name__ == "__main__":
    main()
