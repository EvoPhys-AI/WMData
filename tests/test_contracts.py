from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

from wmdata_standard.contracts import (
    central_registry,
    central_registry_root,
    dataset_contract,
    local_registry_contract,
    metadata_contracts,
    registered_schemas,
    storage_contract,
)


def test_all_contract_files_are_valid_json() -> None:
    root = files("wmdata_standard").joinpath("contracts")
    for name in (
        "dataset.schema.json",
        "local-registry-contract.json",
        "metadata-contracts.json",
        "storage-profile.json",
    ):
        assert isinstance(json.loads(root.joinpath(name).read_text(encoding="utf-8")), dict)


def test_core_identity_has_no_duplicate_clock_or_unit_truth() -> None:
    dataset = dataset_contract()
    assert dataset["properties"]["wmdata_version"]["const"] == "1.0"
    assert set(dataset["required"]) == {
        "wmdata_version",
        "dataset_id",
        "dataset_version",
        "storage_profile",
    }
    for field in ("canonical_clock", "default_units", "schema_registry_version"):
        assert dataset["properties"][field] is False
    trajectories = metadata_contracts()["tables"]["trajectories"]
    assert "dataset_id" not in trajectories["required_fields"]
    assert "dataset_id" in trajectories["forbidden_fields"]


def test_registry_contains_the_official_base_and_closed_hand_schemas() -> None:
    schemas = registered_schemas()["schemas"]
    base_schema_ids = {
        "rgb/frames@v1",
        "depth/z_image@v1",
        "camera_pose/pose9@v1",
        "camera_calibration/pinhole@v1",
        "camera_calibration/pinhole@v2",
        "camera_calibration/opencv_radtan5@v1",
        "camera_calibration/opencv_fisheye4@v1",
        "camera_calibration/fisheye624@v1",
        "camera_calibration/double_sphere@v1",
        "hand/landmarks21@v1",
        "hand/joint_poses25@v1",
        "hand/wrist_pose@v1",
        "hand/mano@v1",
        "hand/mano_flat_mean@v1",
    }
    assert base_schema_ids <= set(schemas)
    assert all(
        re.fullmatch(registered_schemas()["schema_id_pattern"], schema_id)
        for schema_id in schemas
    )
    assert set(local_registry_contract()["reserved_standardized_modalities"]) >= {
        "rgb",
        "depth",
        "camera_pose",
        "hand",
        "camera_calibration",
    }


def test_central_registry_index_resolves_immutable_self_declared_contracts() -> None:
    index = central_registry()
    assert index["registry_format"] == "wmdata_central_registry@v1"
    assert index["specification_revision"] == "1.3.0"
    assert index["wmdata_version"] == "1.0"
    schema_ids = [entry["schema_id"] for entry in index["schemas"]]
    assert len(schema_ids) == len(set(schema_ids))
    for entry in index["schemas"]:
        relative = Path(entry["contract_path"])
        assert not relative.is_absolute()
        assert ".." not in relative.parts
        assert relative.parts[0] == "schemas"
        assert relative.suffix == ".json"
        contract_path = central_registry_root() / relative
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        assert contract["schema_id"] == entry["schema_id"]
        assert contract["modality"] == entry["modality"]


def test_dataset_local_registry_contract_has_one_deterministic_entry_point() -> None:
    contract = local_registry_contract()
    assert contract["path"] == "extensions/registry.json"
    assert contract["registry_format"] == "wmdata_dataset_local_registry@v1"
    assert re.fullmatch(
        contract["schema_id_pattern"], "custom/quality/motion_blur@v1"
    )
    assert re.fullmatch(contract["modality_pattern"], "custom.quality")
    assert contract["reserved_namespaces"] == ["wmdata"]


def test_registered_calibration_models_freeze_projection_contracts() -> None:
    schemas = registered_schemas()["schemas"]
    expected = {
        "camera_calibration/pinhole@v1": {"fx", "fy", "cx", "cy"},
        "camera_calibration/opencv_radtan5@v1": {
            "fx", "fy", "cx", "cy", "k1", "k2", "k3", "p1", "p2"
        },
        "camera_calibration/opencv_fisheye4@v1": {
            "fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4", "alpha"
        },
        "camera_calibration/fisheye624@v1": {
            "fx", "fy", "cx", "cy", "k0", "k1", "k2", "k3", "k4", "k5",
            "p0", "p1", "s0", "s1", "s2", "s3"
        },
        "camera_calibration/double_sphere@v1": {
            "fx", "fy", "cx", "cy", "xi", "alpha"
        },
    }
    for schema_id, model_fields in expected.items():
        schema = schemas[schema_id]
        assert schema["modality"] == "camera_calibration"
        fields = {field["name"]: field for field in schema["fields"]}
        assert model_fields <= set(fields)
        assert all(fields[name]["physical_type"] == "float64" for name in model_fields)
        assert "bound RGB pixel domain" in schema["semantics"]["image_dimensions"]
        assert "Static calibration requires Stream.sample_count=1" in schema[
            "semantics"
        ]["static_contract"]
        assert "projection" in schema["semantics"]
        assert "unprojection" in schema["semantics"]


def test_camera_pose_freezes_r_and_c_frame_semantics() -> None:
    pose = registered_schemas()["schemas"]["camera_pose/pose9@v1"]
    semantics = pose["semantics"]
    assert semantics["transform"] == "T_R_from_C"
    assert "image-right" in semantics["camera_frame_C"]
    assert "image-down" in semantics["camera_frame_C"]
    assert "optical-forward" in semantics["camera_frame_C"]
    assert "right-handed" in semantics["trajectory_reference_frame_R"]
    assert "metric" in semantics["trajectory_reference_frame_R"]
    assert "no prescribed forward/left/up/gravity" in semantics[
        "trajectory_reference_frame_R"
    ]
    pose9 = next(field for field in pose["fields"] if field["name"] == "pose9")
    assert pose9["null_when_status"] == "fail"
    assert "requires pose9 to be null" in semantics["invalid_policy"]


def test_rgb_logical_decode_contract_is_explicit() -> None:
    rgb = registered_schemas()["schemas"]["rgb/frames@v1"]
    logical = rgb["semantics"]["logical_frame"]
    assert logical == {
        "dtype": "uint8",
        "shape": ["H", "W", 3],
        "channel_order": ["R", "G", "B"],
        "value_range": [0, 255],
    }
    fields = {field["name"]: field for field in rgb["fields"]}
    assert fields["logical_frame"]["logical_type"] == "uint8[H,W,3]"


def test_closed_hand_topology_and_payload_shapes_are_resolvable() -> None:
    schemas = registered_schemas()["schemas"]
    landmarks = schemas["hand/landmarks21@v1"]
    joints = schemas["hand/joint_poses25@v1"]
    wrist = schemas["hand/wrist_pose@v1"]
    mano = schemas["hand/mano@v1"]
    mano_flat = schemas["hand/mano_flat_mean@v1"]
    assert len(landmarks["semantics"]["landmark_order"]) == 21
    assert len(joints["semantics"]["joint_order"]) == 25
    assert "-Y" in joints["semantics"]["joint_local_frame"]
    assert "-Z" in wrist["semantics"]["wrist_axes"]
    assert mano["semantics"]["evaluation"] == "use_pca=false and flat_hand_mean=false"
    assert "before the model-internal pose_mean" in mano["semantics"][
        "hand_pose_contract"
    ]
    assert "PCA coefficients" in mano["semantics"]["pca_conversion_contract"]
    assert "never pre-add pose_mean" in mano["semantics"][
        "pca_conversion_contract"
    ]
    assert "indices 1..15" in mano["semantics"]["hand_pose_contract"]
    assert "right-handed rotation vector in radians" in mano["semantics"][
        "axis_angle_contract"
    ]
    assert "left-hand model" in mano["semantics"]["side_model_contract"]
    assert mano_flat["semantics"]["evaluation"] == (
        "use_pca=false and flat_hand_mean=true"
    )
    assert "disabled (zero)" in mano_flat["semantics"]["hand_pose_contract"]
    assert "do not add hands_mean" in mano_flat["semantics"][
        "pca_conversion_contract"
    ]
    assert "p_flat - hands_mean" in mano_flat["semantics"][
        "mean_convention_conversion"
    ]
    assert mano_flat["fields"] == mano["fields"]
    logical = {
        schema_id: {
            field["name"]: field.get("logical_type")
            for field in spec["fields"]
        }
        for schema_id, spec in schemas.items()
    }
    assert logical["hand/landmarks21@v1"]["positions_ref"] == "float32[21,3]"
    assert logical["hand/joint_poses25@v1"]["joint_pose_ref"] == "float32[25,9]"
    assert logical["hand/wrist_pose@v1"]["wrist_pose9"] == "float32[9]"
    assert logical["hand/mano@v1"]["hand_pose_axis_angle"] == "float32[15,3]"
    assert logical["hand/mano@v1"]["betas"] == "float32[10]"
    assert logical["hand/mano_flat_mean@v1"]["hand_pose_axis_angle"] == (
        "float32[15,3]"
    )
    assert logical["hand/mano_flat_mean@v1"]["betas"] == "float32[10]"


def test_video_contract_is_directly_resolvable_from_files() -> None:
    storage = storage_contract()
    assert storage["allowed_object_roots"] == ["data", "extensions"]
    assert set(storage["tables"]) == {"files", "extents"}
    files_spec = storage["tables"]["files"]
    assert "video_spec_id" in files_spec["forbidden_fields"]
    assert {
        "video_codec",
        "video_width",
        "video_height",
        "video_pixel_format",
        "video_time_base_num",
        "video_time_base_den",
        "video_gop_size",
    } == set(files_spec["conditional_fields"])
    assert files_spec["conditional_fields"]["video_gop_size"].get(
        "required_when_applicable", False
    )
    assert storage["format_versions"]["video"] == []
    assert "video" in storage["open_format_version_storage_types"]
    assert storage["required_stream_content_types"]["rgb/frames@v1"] == [
        "rgb_video"
    ]
    assert "rgb_frames" not in storage["content_types"]
    video_rules = " ".join(storage["video_reference_profile"]["rules"])
    assert "does not freeze one video format_version" in video_rules
    assert "MAY reference a compatible video File" in video_rules


def test_every_central_schema_has_a_storage_profile_mapping() -> None:
    schema_ids = set(registered_schemas()["schemas"])
    storage = storage_contract()
    required = storage["required_stream_content_types"]
    mapped = {
        schema_id
        for content in storage["content_types"].values()
        for schema_id in content["schema_ids"]
    }
    assert schema_ids <= mapped
    assert schema_ids <= set(required)
    for schema_id in schema_ids:
        allowed_content = {
            content_type
            for content_type, contract in storage["content_types"].items()
            if schema_id in contract["schema_ids"]
        }
        assert set(required[schema_id]) <= allowed_content


def test_depth_contract_is_camera_local_and_uses_image_storage() -> None:
    schemas = registered_schemas()["schemas"]
    depth = schemas["depth/z_image@v1"]
    assert depth["modality"] == "depth" and depth["spatial"] is False
    fields = {field["name"]: field for field in depth["fields"]}
    assert set(fields) == {"timestamp_ns", "depth_m", "valid_mask", "status", "fail_reason"}
    assert fields["depth_m"]["logical_type"] == "float32[H,W]"
    assert fields["valid_mask"]["logical_type"] == "uint8[H,W]"
    required = storage_contract()["required_stream_content_types"]
    assert required["depth/z_image@v1"] == ["depth_image"]
    assert required["camera_calibration/pinhole@v2"] == ["camera_calibration"]
    assert schemas["camera_calibration/pinhole@v1"]["fields"] == schemas["camera_calibration/pinhole@v2"]["fields"]
    assert "RGB or depth" in schemas["camera_calibration/pinhole@v2"]["semantics"]["binding"]


def test_stream_sample_count_is_explicitly_nonnegative() -> None:
    streams = metadata_contracts()["tables"]["streams"]
    assert streams["value_constraints"]["sample_count"] == "nonnegative_integer"


def test_source_refs_freeze_fields_not_source_system_values() -> None:
    contract = metadata_contracts()
    provenance = contract["tables"]["provenance"]
    assert provenance["source_ref_fields"] == [
        "kind",
        "namespace",
        "object_id",
        "checksum",
    ]
    assert "does not freeze" in provenance["source_ref_semantics"]
    assert "source_ref_kinds" not in contract
    assert "config_digest_pattern" not in contract


def test_no_open_hand_profile_or_anchor_camera_second_truth() -> None:
    contracts = [
        dataset_contract(),
        metadata_contracts(),
        registered_schemas(),
        storage_contract(),
    ]
    text = json.dumps(contracts, sort_keys=True)
    assert "hand_profile_id" not in text
    assert "world_anchor_camera_frame_id" in metadata_contracts()["tables"]["streams"][
        "forbidden_fields"
    ]
