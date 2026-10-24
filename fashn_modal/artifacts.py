"""Durable artifact, comparison, bundle, and history helpers."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping
import zipfile

from .config import MAX_HISTORY_ROWS
from .core import validate_test_id


BUNDLE_FILES = (
    "person.png",
    "garment.png",
    "result.png",
    "comparison.png",
    "metadata.json",
)


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
    temporary.replace(path)


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True).encode("utf-8")
    write_bytes_atomic(path, payload)


def comparison_png(person_image: Any, garment_image: Any, result_image: Any) -> bytes:
    from PIL import Image, ImageDraw, ImageOps

    panels = (
        ("PERSON", person_image.convert("RGB")),
        ("GARMENT", garment_image.convert("RGB")),
        ("RESULT", result_image.convert("RGB")),
    )
    panel_width, panel_height, header_height = 420, 620, 48
    canvas = Image.new(
        "RGB",
        (panel_width * len(panels), panel_height + header_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(panels):
        fitted = ImageOps.contain(image, (panel_width - 24, panel_height - 24))
        x = index * panel_width + (panel_width - fitted.width) // 2
        y = header_height + (panel_height - fitted.height) // 2
        canvas.paste(fitted, (x, y))
        draw.text((index * panel_width + 16, 16), label, fill="black")

    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def result_bundle(files: Mapping[str, bytes], metadata: Mapping[str, Any]) -> bytes:
    required_images = set(BUNDLE_FILES) - {"metadata.json"}
    missing = sorted(required_images - set(files))
    if missing:
        raise ValueError(f"Bundle is missing: {', '.join(missing)}")

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(required_images):
            if Path(name).name != name:
                raise ValueError("Unsafe bundle filename")
            archive.writestr(name, files[name])
        archive.writestr(
            "metadata.json",
            json.dumps(dict(metadata), indent=2, sort_keys=True),
        )
    return buffer.getvalue()


def load_history(root: Path, limit: int = 20) -> list[dict[str, Any]]:
    bounded_limit = max(1, min(int(limit), MAX_HISTORY_ROWS))
    records: list[dict[str, Any]] = []
    if not root.exists():
        return records

    for metadata_path in root.glob("*/metadata.json"):
        try:
            record = json.loads(metadata_path.read_text(encoding="utf-8"))
            record["test_id"] = validate_test_id(record.get("test_id", ""))
            records.append(record)
        except (OSError, ValueError, json.JSONDecodeError):
            continue

    records.sort(
        key=lambda item: item.get("completed_at_utc") or item.get("created_at_utc") or "",
        reverse=True,
    )
    return records[:bounded_limit]


def history_rows(records: list[Mapping[str, Any]]) -> list[list[Any]]:
    return [
        [
            record.get("test_id", ""),
            record.get("status", ""),
            record.get("created_at_utc", ""),
            record.get("category", ""),
            record.get("photo_type", ""),
            record.get("steps", ""),
            record.get("seed", ""),
            record.get("duration_seconds", ""),
        ]
        for record in records
    ]


def load_test_bundle(root: Path, test_id: str) -> bytes:
    safe_id = validate_test_id(test_id)
    path = root / safe_id / "bundle.zip"
    if not path.is_file():
        raise FileNotFoundError(f"No bundle exists for test {safe_id}")
    return path.read_bytes()

