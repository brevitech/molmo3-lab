"""Unit tests for canonical Molmo3 grounding, mask RLE, and 3D parsers."""

import numpy as np

from backend.core.parsers import parse_mlx_decoded, project_box3d_corners, rle_to_mask


def _encode_rle_col_major(mask: np.ndarray) -> dict:
    """Helper to produce uncompressed/list-format or COCO compressed RLE."""
    h, w = mask.shape
    flat = mask.reshape(-1, order="F")
    counts = []
    cur = False
    run = 0
    for val in flat:
        if bool(val) == cur:
            run += 1
        else:
            counts.append(run)
            cur = bool(val)
            run = 1
    counts.append(run)
    return {"size": [h, w], "counts": counts}


def test_rle_to_mask_and_parse_segmentation():
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:10, 5:11] = True
    rle = _encode_rle_col_major(mask)

    decoded_mask = rle_to_mask(rle)
    assert decoded_mask.shape == (16, 16)
    assert np.array_equal(decoded_mask, mask)

    doc = {
        "text": '<seg id="1">red square</seg>',
        "multi_modal": [
            {
                "type": "segmentation",
                "label": "red square",
                "masks": [rle],
                "mm_ids": [0],
                "confidence": 0.92,
            }
        ],
    }
    parsed = parse_mlx_decoded(doc, doc["text"], image_sizes=[(16, 16)])
    assert len(parsed["masks"]) == 1
    assert parsed["masks"][0]["area_px"] == 36
    assert parsed["masks"][0]["png_data_url"].startswith("data:image/png;base64,")
    assert parsed["display_text"] == "red square"


def test_parse_points_and_3d_box_projection():
    k = [[400.0, 0.0, 200.0], [0.0, 400.0, 200.0], [0.0, 0.0, 1.0]]
    box = {
        "mm_ix": 0,
        "center": [0.0, 0.0, 2.0],
        "size": [0.5, 0.5, 0.5],
        "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "depth": 2.0,
        "center_2d_norm": [0.5, 0.5],
    }
    corners = project_box3d_corners(box, k, 400, 400)
    assert corners is not None
    assert len(corners) == 8

    doc = {
        "text": '<points id="1">cup</points>',
        "multi_modal": [
            {
                "type": "points",
                "label": "cup",
                "confidence": 0.88,
                "coordinates": [{"mm_ix": 0, "x": 100.0, "y": 200.0, "x_norm": 0.25, "y_norm": 0.5}],
            },
            {
                "type": "bounding_boxes_3d",
                "label": "cup",
                "K": k,
                "coordinates": [box],
            },
        ],
    }
    parsed = parse_mlx_decoded(doc, doc["text"], image_sizes=[(400, 400)])
    assert len(parsed["points"]) == 1
    assert parsed["points"][0]["x_norm"] == 0.25
    assert len(parsed["boxes_3d"]) == 1
    assert len(parsed["boxes_3d"][0]["corners_2d_norm"]) == 8
