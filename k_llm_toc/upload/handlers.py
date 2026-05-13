from __future__ import annotations

import csv
import io
import json
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any

import aiofiles

from k_llm_toc.config import load_paths
from k_llm_toc.models import ObsField, VisionTaskSpec
from k_llm_toc.upload.schemas import EnvSchema


async def save_env_schema(schema: EnvSchema) -> dict[str, Any]:
    paths = load_paths()
    upload_id = uuid.uuid4().hex[:16]
    root = paths.artifacts_dir / "uploads" / upload_id
    root.mkdir(parents=True, exist_ok=True)
    p = root / "env_schema.json"
    async with aiofiles.open(p, "w", encoding="utf-8") as f:
        await f.write(schema.model_dump_json(indent=2))
    obs_dim, act_dim = _infer_dims(schema)
    return {
        "upload_id": upload_id,
        "validation_status": "ok",
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "path": str(p),
    }


def _infer_dims(schema: EnvSchema) -> tuple[int, int]:
    obs = schema.obs_space
    act = schema.act_space
    od = 0
    ad = 0
    if obs.get("type") == "Box":
        sh = obs.get("shape", [])
        od = int(sh[0]) if isinstance(sh, list) and len(sh) == 1 else int(obs.get("dim", 0) or 0)
        if not od and isinstance(sh, list):
            od = 1
            for x in sh:
                od *= int(x)
    elif obs.get("type") == "Discrete":
        od = int(obs.get("n", 1))
    if act.get("type") == "Discrete":
        ad = int(act.get("n", 1))
    elif act.get("type") == "Box":
        sh = act.get("shape", [])
        ad = int(sh[0]) if isinstance(sh, list) and len(sh) == 1 else 1
        if isinstance(sh, list):
            ad = 1
            for x in sh:
                ad *= int(x)
    return od, ad


async def validate_and_store_zip_images(file_bytes: bytes, task_spec_json: str) -> dict[str, Any]:
    """
    Expect ImageFolder layout inside zip: class_dirs/*.jpg
    """
    paths = load_paths()
    upload_id = uuid.uuid4().hex[:16]
    root = paths.artifacts_dir / "uploads" / upload_id
    root.mkdir(parents=True, exist_ok=True)

    zf = zipfile.ZipFile(io.BytesIO(file_bytes))
    zf.extractall(root)

    # Find dirs with images
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    classes: dict[str, int] = {}
    n_images = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            cls = p.parent.name
            classes[cls] = classes.get(cls, 0) + 1
            n_images += 1

    if len(classes) < 1:
        raise ValueError("ZIP must contain at least one image file (.jpg/.png) in subfolders.")

    preview = sorted(classes.keys())[:5]
    meta = json.loads(task_spec_json) if task_spec_json else {}
    async with aiofiles.open(root / "task_spec.json", "w", encoding="utf-8") as f:
        await f.write(json.dumps(meta, indent=2))

    return {
        "upload_id": upload_id,
        "n_classes": len(classes),
        "n_images": n_images,
        "preview_classes": preview,
        "path": str(root),
    }


def _validate_zip_has_image_subdirs(root: Path) -> None:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    subdirs_with_images = 0
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        has_img = any(f.is_file() and f.suffix.lower() in exts for f in sub.rglob("*"))
        if has_img:
            subdirs_with_images += 1
    if subdirs_with_images < 1:
        raise ValueError("No image subdirectories found in zip")


def _vision_feature_worker(upload_root: Path) -> None:
    status_path = upload_root / "status.json"
    feat_path = upload_root / "features.npy"
    try:
        from k_llm_toc.envs.dataset_sampler import extract_vision_features_to_disk

        info = extract_vision_features_to_disk(upload_root / "images", feat_path)
        status_path.write_text(
            json.dumps(
                {
                    "status": "ready",
                    "error": None,
                    "n_features_extracted": int(info.n_rows * info.n_features),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as e:  # noqa: BLE001
        status_path.write_text(
            json.dumps({"status": "failed", "error": str(e), "n_features_extracted": None}, indent=2),
            encoding="utf-8",
        )


async def store_vision_dataset_zip_slice1(file_bytes: bytes, task_spec: VisionTaskSpec) -> dict[str, Any]:
    """
    Spec layout: dataset.zip on disk, unzip to images/, background ResNet features → features.npy + status.json.
    """
    paths = load_paths()
    upload_id = str(uuid.uuid4())
    root = paths.artifacts_dir / "uploads" / upload_id
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset.zip").write_bytes(file_bytes)

    img_root = root / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(io.BytesIO(file_bytes))
    zf.extractall(img_root)

    _validate_zip_has_image_subdirs(img_root)

    exts = {".jpg", ".jpeg", ".png", ".webp"}
    classes: dict[str, int] = {}
    n_images = 0
    for p in img_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            cls = p.parent.name
            classes[cls] = classes.get(cls, 0) + 1
            n_images += 1

    preview = sorted(classes.keys())[:5]
    async with aiofiles.open(root / "task_spec.json", "w", encoding="utf-8") as f:
        await f.write(json.dumps(task_spec.model_dump(), indent=2))

    (root / "status.json").write_text(
        json.dumps({"status": "pending", "error": None, "n_features_extracted": None}, indent=2),
        encoding="utf-8",
    )

    th = threading.Thread(target=_vision_feature_worker, args=(root,), daemon=True)
    th.start()

    return {
        "upload_id": upload_id,
        "n_classes": len(classes),
        "n_images": n_images,
        "preview_classes": preview,
        "feature_extraction_status": "pending",
    }


async def store_csv_tabular_slice1(file_bytes: bytes) -> dict[str, Any]:
    paths = load_paths()
    upload_id = str(uuid.uuid4())
    root = paths.artifacts_dir / "uploads" / upload_id
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "data.csv"
    csv_path.write_bytes(file_bytes)

    text = file_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if len(rows) < 6:
        raise ValueError("CSV must have a header and at least 5 data rows")
    header = rows[0]
    if len(header) < 2:
        raise ValueError("CSV must have at least 2 columns")

    data_rows = rows[1:6]
    inferred_fields: list[dict[str, Any]] = []
    for i, col in enumerate(header):
        col_vals = [r[i] if i < len(r) else "" for r in rows[1:]]
        numeric = True
        for v in col_vals:
            if v.strip() == "":
                continue
            try:
                float(v)
            except ValueError:
                numeric = False
                break
        if numeric:
            inferred_fields.append(
                ObsField(name=col, type="continuous", low=-1e9, high=1e9).model_dump()
            )
        else:
            inferred_fields.append(ObsField(name=col, type="discrete", n_values=max(2, len(set(col_vals)))).model_dump())

    preview_rows: list[dict[str, str]] = []
    for r in rows[1:4]:
        preview_rows.append({header[j]: r[j] if j < len(r) else "" for j in range(len(header))})

    inferred_path = root / "inferred_schema.json"
    inferred_path.write_text(json.dumps({"obs_fields": inferred_fields}, indent=2), encoding="utf-8")

    return {
        "upload_id": upload_id,
        "n_rows": len(rows) - 1,
        "n_cols": len(header),
        "inferred_obs_fields": inferred_fields,
        "preview_rows": preview_rows,
    }
