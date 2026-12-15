"""Unified structured parsers for Molmo3 pointing, segmentation, 3D spatial, and video outputs."""

from __future__ import annotations

import base64
import io
import re
from typing import Any

import numpy as np
from PIL import Image

# Palette for overlaying multiple segmentation masks cleanly
MASK_PALETTE = [
    (255, 79, 109, 130),
    (56, 189, 248, 130),
    (52, 211, 153, 130),
    (251, 191, 36, 130),
    (167, 139, 250, 130),
]

MARKUP_TAG_RE = re.compile(r"<[^>]+>")


def rle_to_mask(rle: dict[str, Any]) -> np.ndarray:
    """Decode COCO compressed RLE dict {'size': [H, W], 'counts': str} to bool [H, W] mask."""
    h, w = rle["size"]
    s = rle["counts"]
    if isinstance(s, list):
        # Uncompressed RLE fallback
        flat = np.zeros(h * w, dtype=bool)
        pos = 0
        for i, c in enumerate(s):
            flat[pos : pos + c] = i % 2 == 1
            pos += c
        return flat.reshape((h, w), order="F")

    counts, p = [], 0
    while p < len(s):
        x = k = 0
        more = True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p, k = p + 1, k + 1
            if not more and c & 0x10:
                x |= -1 << (5 * k)
        counts.append(x + (counts[-2] if len(counts) > 2 else 0))

    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    for i, c in enumerate(counts):
        flat[pos : pos + c] = i % 2 == 1
        pos += c
    return flat.reshape((h, w), order="F")


def mask_to_rgba_base64(mask: np.ndarray, color: tuple[int, int, int, int]) -> str:
    """Encode a 2D boolean mask into a transparent RGBA PNG data URL."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask] = color
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def project_box3d_corners(
    box: dict[str, Any],
    k_matrix: list[list[float]] | None,
    img_w: int,
    img_h: int,
) -> list[list[float]] | None:
    """Project an oriented 3D bounding box to 8 normalized [x_norm, y_norm] 2D image corners."""
    center = box.get("center")
    size = box.get("size")
    rot = box.get("rotation")
    if not center or not size or not rot or not k_matrix:
        return None
    try:
        cx, cy, cz = [float(v) for v in center]
        w, h, length = [float(v) for v in size]
        r_mat = np.asarray(rot, dtype=np.float64)
        k = np.asarray(k_matrix, dtype=np.float64)
        dx, dy, dz = w / 2.0, h / 2.0, length / 2.0
        local_corners = np.array(
            [
                [-dx, -dy, -dz],
                [dx, -dy, -dz],
                [dx, dy, -dz],
                [-dx, dy, -dz],
                [-dx, -dy, dz],
                [dx, -dy, dz],
                [dx, dy, dz],
                [-dx, dy, dz],
            ],
            dtype=np.float64,
        )
        world = (local_corners @ r_mat.T) + np.array([cx, cy, cz], dtype=np.float64)
        projected = []
        for pt in world:
            z = max(float(pt[2]), 1e-4)
            u = float((k[0, 0] * pt[0] / z) + k[0, 2])
            v = float((k[1, 1] * pt[1] / z) + k[1, 2])
            projected.append([round(u / img_w, 5), round(v / img_h, 5)])
        return projected
    except Exception:
        return None


def parse_mlx_decoded(
    decoded: dict[str, Any],
    raw_text: str,
    image_sizes: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Normalize Molmo3Processor.decode_text() output into canonical UI overlay structures."""
    clean_text = decoded.get("text", raw_text)
    elements = decoded.get("multi_modal") or []

    points: list[dict[str, Any]] = []
    masks: list[dict[str, Any]] = []
    points_3d: list[dict[str, Any]] = []
    normals: list[dict[str, Any]] = []
    boxes_3d: list[dict[str, Any]] = []
    camera: list[dict[str, Any]] = []
    video_tracks: list[dict[str, Any]] = []

    mask_idx = 0
    for el in elements:
        el_type = el.get("type")
        label = el.get("label")
        conf = el.get("confidence")

        if el_type == "points":
            for c in el.get("coordinates") or []:
                points.append(
                    {
                        "mm_ix": c.get("mm_ix", 0),
                        "x": c.get("x"),
                        "y": c.get("y"),
                        "x_norm": c.get("x_norm"),
                        "y_norm": c.get("y_norm"),
                        "label": label or f"point {len(points) + 1}",
                        "confidence": conf,
                    }
                )
        elif el_type == "segmentation":
            mm_ids = el.get("mm_ids") or [0] * len(el.get("masks") or [])
            for rle, mm_ix in zip(el.get("masks") or [], mm_ids):
                if rle is None:
                    continue
                mask_arr = rle_to_mask(rle)
                color = MASK_PALETTE[mask_idx % len(MASK_PALETTE)]
                mask_idx += 1
                masks.append(
                    {
                        "mm_ix": mm_ix,
                        "label": label or f"segment {mask_idx}",
                        "size": rle.get("size"),
                        "area_px": int(mask_arr.sum()),
                        "png_data_url": mask_to_rgba_base64(mask_arr, color),
                        "confidence": conf,
                    }
                )
        elif el_type == "points_3d":
            for c in el.get("coordinates") or []:
                points_3d.append(
                    {
                        "mm_ix": c.get("mm_ix", 0),
                        "x": c.get("x"),
                        "y": c.get("y"),
                        "x_norm": c.get("x_norm"),
                        "y_norm": c.get("y_norm"),
                        "depth_m": c.get("depth"),
                        "label": label,
                    }
                )
        elif el_type == "points_normal":
            flags = el.get("flags") or []
            for idx, c in enumerate(el.get("coordinates") or []):
                normals.append(
                    {
                        "mm_ix": c.get("mm_ix", 0),
                        "x": c.get("x"),
                        "y": c.get("y"),
                        "x_norm": c.get("x_norm"),
                        "y_norm": c.get("y_norm"),
                        "nx": c.get("nx"),
                        "ny": c.get("ny"),
                        "nz": c.get("nz"),
                        "attainable": (flags[idx] != 0) if idx < len(flags) else True,
                        "label": label,
                    }
                )
        elif el_type == "bounding_boxes_3d":
            k_matrix = el.get("K")
            for box in el.get("coordinates") or []:
                mm_ix = box.get("mm_ix", 0)
                w, h = image_sizes[mm_ix] if image_sizes and mm_ix < len(image_sizes) else (1, 1)
                corners_norm = project_box3d_corners(box, k_matrix, w, h)
                boxes_3d.append(
                    {
                        "mm_ix": mm_ix,
                        "label": label,
                        "center": box.get("center"),
                        "size": box.get("size"),
                        "rotation": box.get("rotation"),
                        "depth_m": box.get("depth"),
                        "center_2d_norm": box.get("center_2d_norm"),
                        "corners_2d_norm": corners_norm,
                        "object_id": box.get("object_id"),
                        "time": box.get("time"),
                    }
                )
        elif el_type == "camera_intrinsics":
            camera.extend(el.get("coordinates") or [])
        elif el_type in ("video_points", "video_tracks"):
            for c in el.get("coordinates") or []:
                video_tracks.append(
                    {
                        "mm_ix": c.get("mm_ix", 0),
                        "object_id": c.get("object_id"),
                        "time": c.get("time"),
                        "x": c.get("x"),
                        "y": c.get("y"),
                        "x_norm": c.get("x_norm"),
                        "y_norm": c.get("y_norm"),
                        "label": label,
                    }
                )

    display_text = MARKUP_TAG_RE.sub("", clean_text).strip() or clean_text.strip()
    return {
        "text": clean_text,
        "display_text": display_text,
        "raw_text": raw_text,
        "points": points,
        "masks": masks,
        "points_3d": points_3d,
        "normals": normals,
        "boxes_3d": boxes_3d,
        "camera": camera,
        "video_tracks": video_tracks,
    }
