"""Wire format and reconstruction for hand/mano_wilor@v1 (metres)."""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa

SCHEMA_ID = "hand/mano_wilor@v1"
METHOD_ID = "evophys/wilor_mano@v1"
LEGACY_METHOD_IDS = ("evophys/fastgarland_wilor_mano@v1",)
WRIST_BASIS = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])


def reflection(side):
    if side not in ("left", "right"):
        raise ValueError(f"invalid physical hand side: {side!r}")
    return np.diag([-1., 1., 1.]) if side == "left" else np.eye(3)


def place_fused_mesh(vertices, model_wrist, row, side):
    """Place zero-root-rotation RIGHT MANO geometry at the final temporal wrist."""
    basis = np.asarray(row["global_orient_ref"]) @ reflection(side)
    return (np.asarray(vertices) - model_wrist) @ basis.T + row["wrist_ref"]


def place_observed_mesh(vertices, observation, side):
    """Place RIGHT MANO output evaluated with the stored local root rotation."""
    local = np.asarray(vertices) @ reflection(side) + observation["translation_local"]
    camera = local @ np.asarray(observation["camera_from_local"]).T
    transform = np.asarray(observation["ref_from_camera"])
    return camera @ transform[:3, :3].T + transform[:3, 3]


def payload_schema(*, save_raw_mano=False):
    # Nullable fixed-size lists have incompatible Parquet encodings across
    # supported Arrow versions. Enforce logical shapes on values instead.
    vec = pa.list_(pa.float32())
    mat = pa.list_(vec)
    raw_vec = pa.list_(pa.float64())
    raw_mat = pa.list_(raw_vec)
    observation = pa.struct([
        ("camera_id", pa.string()), ("video_index", pa.int64()),
        ("camera_timestamp_ns", pa.int64()), ("accepted", pa.bool_()),
        ("global_orient_local", raw_mat), ("hand_pose", pa.list_(raw_mat)),
        ("betas", raw_vec), ("pred_cam", raw_vec), ("translation_local", raw_vec),
        ("camera_from_local", raw_mat), ("ref_from_camera", raw_mat),
    ])
    return pa.schema([
        ("timestamp_ns", pa.int64()), ("wrist_ref", vec),
        ("global_orient_ref", mat), ("hand_pose", pa.list_(mat)), ("betas", vec),
        ("estimate_kind", pa.string()),
        *([("raw_observations", pa.list_(observation))] if save_raw_mano else []),
        ("status", pa.string()), ("fail_reason", pa.string()),
    ])


def validate_schema(schema):
    for field in payload_schema(save_raw_mano="raw_observations" in schema.names):
        if field.name == "fail_reason" and field.name not in schema.names:
            continue
        if field.name not in schema.names or schema.field(field.name).type != field.type:
            raise ValueError(f"invalid WiLoR MANO field {field.name}, expected {field.type}")
    try:
        assets = json.loads((schema.metadata or {})[b"wilor_assets"])
    except (KeyError, ValueError) as exc:
        raise ValueError("missing or invalid WiLoR asset metadata") from exc
    if not isinstance(assets, dict) or not (assets.get("MANO_RIGHT.pkl") or assets.get("external_estimator")):
        raise ValueError("WiLoR asset metadata must identify the MANO model")
    return assets


def rows_to_table(rows, schema):
    """Build a Parquet row group without materializing all nested Python lists at once."""
    def lists(mapping):
        return {key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in mapping.items()}

    require_pred_cam = "MANO_RIGHT.pkl" in validate_schema(schema)
    save_raw_mano = "raw_observations" in schema.names
    batches = []
    for start in range(0, len(rows), 128):
        encoded = []
        for row in rows[start:start + 128]:
            if ("raw_observations" in row) != save_raw_mano:
                raise ValueError("MANO row does not match the raw observation retention mode")
            validate_row(row, require_pred_cam=require_pred_cam)
            values = lists(row)
            if save_raw_mano:
                values["raw_observations"] = [lists(obs) for obs in row["raw_observations"]]
            encoded.append(values)
        batches.append(pa.RecordBatch.from_pylist(encoded, schema=schema))
    return pa.Table.from_batches(batches, schema=schema)


def _rotation(value, shape):
    # NumPy's determinant does not support float16 WiLoR inference output.
    r = np.asarray(value, dtype=np.float64)
    return (r.shape == shape and np.isfinite(r).all()
            and np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=2e-3, rtol=0)
            and np.allclose(np.linalg.det(r), 1., atol=2e-3, rtol=0))


def _finite_array(value, shape):
    v = np.asarray(value)
    return v.shape == shape and np.isfinite(v).all()


def validate_row(row, *, require_pred_cam=False):
    """Raise ValueError for invalid fused state or unreplayable raw observations."""
    fields = ("wrist_ref", "global_orient_ref", "hand_pose", "betas")
    if row["status"] == "fail":
        if (any(row[k] is not None for k in fields) or row["estimate_kind"] != "missing"
                or not row.get("fail_reason")):
            raise ValueError("failed MANO state requires null parameters and a reason")
    elif (row["status"] != "valid" or row["estimate_kind"] not in ("measured", "predicted")
          or row.get("fail_reason") is not None or not _finite_array(row["wrist_ref"], (3,))
          or not _finite_array(row["betas"], (10,)) or not _rotation(row["global_orient_ref"], (3, 3))
          or not _finite_array(row["hand_pose"], (15, 3, 3))):
        raise ValueError("invalid fused MANO parameters")
    if "raw_observations" not in row:
        return
    observations = row["raw_observations"]
    if not isinstance(observations, list):
        raise ValueError("MANO observations must be a list")
    for obs in observations:
        transform = np.asarray(obs["ref_from_camera"])
        # Preserve model matrix values verbatim, including FP16 orthogonality error.
        if (not obs["camera_id"] or obs["video_index"] < 0 or obs["camera_timestamp_ns"] < 0
                or not isinstance(obs["accepted"], (bool, np.bool_))
                or not _finite_array(obs["global_orient_local"], (3, 3))
                or not _finite_array(obs["hand_pose"], (15, 3, 3))
                or ((require_pred_cam or obs["pred_cam"] is not None) and not _finite_array(obs["pred_cam"], (3,)))
                or not _finite_array(obs["betas"], (10,)) or not _finite_array(obs["translation_local"], (3,))
                or not _rotation(obs["camera_from_local"], (3, 3))
                or transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not _rotation(transform[:3, :3], (3, 3))
                or not np.allclose(transform[3], [0, 0, 0, 1])):
            raise ValueError("invalid raw WiLoR observation or camera transform")
    if row["estimate_kind"] == "measured" and not any(o["accepted"] for o in observations):
        raise ValueError("measured MANO state requires an accepted observation")
