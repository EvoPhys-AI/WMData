"""Geometry predicates; these do not infer image occlusion or annotation accuracy."""
from __future__ import annotations

from bisect import bisect_left
import math
import numpy as np
from wmdata_qc_review.common import project_camera_points


def validate_domain(domain):
    if domain is None:
        return {}
    allowed = {'valid_radius_px', 'max_solid_angle_rad', 'valid_center_px', 'source'}
    if not isinstance(domain, dict) or set(domain) - allowed:
        raise ValueError('camera domain must be an object with known domain fields')
    if domain and (not isinstance(domain.get('source'), str) or not domain['source'].strip()):
        raise ValueError('camera domain requires its actual calibration source')
    for key in ('valid_radius_px', 'max_solid_angle_rad'):
        if key in domain:
            value = domain[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
    if domain.get('max_solid_angle_rad', math.pi) > math.pi:
        raise ValueError('max_solid_angle_rad cannot exceed pi')
    if 'valid_center_px' in domain:
        center = domain['valid_center_px']
        if (not isinstance(center, (list, tuple)) or len(center) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in center)):
            raise ValueError('valid_center_px must be finite [x,y]')
    return domain


def nearest_row(rows, timestamp_ns, max_delta_ns):
    """Use the closest observation, including an invalid closest observation.

    Never search past a failed observation for an older valid hand or camera pose.
    Ties select the earlier sample. Caller validates strictly increasing timestamps.
    """
    if not rows:
        return None
    i = bisect_left(rows, timestamp_ns, key=lambda row: row['timestamp_ns'])
    candidates = rows[max(0, i - 1): min(len(rows), i + 1)]
    row = min(candidates, key=lambda r: (abs(r['timestamp_ns'] - timestamp_ns), r['timestamp_ns']))
    return row if abs(row['timestamp_ns'] - timestamp_ns) <= max_delta_ns else None


def classify_points(points_camera, calibration, margin_ratio=0.01, domain=None):
    """Check projected skeleton support against one camera's verified image domain.

    true is an out-of-frame candidate; false only means all encoded joints pass
    this geometric test. Skin between joints, occlusion and erroneous 3D labels
    are outside the predicate. A 1% short-edge margin absorbs near-border
    projection uncertainty; it is exploratory and not fitted on review examples.
    """
    result = {'label': 'unknown', 'reason': 'invalid_geometry', 'metrics': {}, 'pixels': None}
    points = np.asarray(points_camera, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) not in (21, 25)
            or not np.isfinite(points).all()):
        return result
    if np.max(np.linalg.norm(points - points[0], axis=1)) <= 1e-6:
        result['reason'] = 'degenerate_hand'
        return result
    if calibration.status != 'valid' or calibration.width <= 0 or calibration.height <= 0:
        result['reason'] = 'invalid_calibration'
        return result
    # Direct evaluate callers may not have run Core's focal-length validation.
    if any(not isinstance(calibration.parameters.get(key), (int, float))
           or not math.isfinite(calibration.parameters[key]) or calibration.parameters[key] <= 0
           for key in ('fx', 'fy')):
        result['reason'] = 'invalid_calibration'
        return result
    if not math.isfinite(margin_ratio) or not 0 <= margin_ratio < 0.25:
        raise ValueError('border_margin_ratio must be finite in [0, 0.25)')
    domain = validate_domain(domain)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        pixels, _ = project_camera_points(points, calibration)
    finite = np.isfinite(pixels).all(axis=1)
    result['pixels'] = [[float(x), float(y)] if ok else None for (x, y), ok in zip(pixels, finite)]
    norms = np.linalg.norm(points, axis=1)
    if np.any(norms <= 1e-12):
        result['reason'] = 'singular_camera_point'
        return result
    theta = np.arccos(np.clip(points[:, 2] / norms, -1, 1))
    margin = margin_ratio * min(calibration.width, calibration.height)
    # Continuous pixel support follows center-at-integer calibration convention.
    distance = np.minimum.reduce([pixels[:, 0] + 0.5, pixels[:, 1] + 0.5,
                                  calibration.width - 0.5 - pixels[:, 0],
                                  calibration.height - 0.5 - pixels[:, 1]])
    result['metrics'] = {'joint_count': len(points), 'finite_projection_count': int(finite.sum()),
                         'margin_px': margin, 'rect_outside_count': int((distance < 0).sum()),
                         'minimum_rect_distance_px': float(distance[finite].min()) if finite.any() else None,
                         'max_ray_angle_rad': float(theta.max()), 'camera_model': calibration.model,
                         'domain_source': domain.get('source')}
    if calibration.model == 'fisheye624' and not all(k in domain for k in ('valid_radius_px', 'max_solid_angle_rad')):
        result['reason'] = 'fisheye_valid_domain_unavailable'
        return result
    outside_model = np.zeros(len(points), dtype=bool)
    if calibration.model not in {'fisheye624', 'double_sphere'}:
        if np.any(np.abs(points[:, 2]) <= 1e-12):
            result['reason'] = 'singular_camera_plane'
            return result
        outside_model = points[:, 2] < 0
    if 'max_solid_angle_rad' in domain:
        outside_model |= theta > domain['max_solid_angle_rad']
    if calibration.model == 'fisheye624' and outside_model.any():
        # Fisheye624 calibration rejects rays beyond its calibrated FOV/profile
        # limit is not independent evidence that the physical hand is cropped.
        # In particular, extrapolated pixels cannot establish circle truncation.
        result['metrics']['outside_model_count'] = int(outside_model.sum())
        result['reason'] = 'projection_outside_calibrated_domain'
        return result
    if np.any(~finite & ~outside_model):
        result['reason'] = 'projection_domain_or_calibration_failure'
        return result
    if 'valid_radius_px' in domain:
        center = domain.get('valid_center_px', [calibration.parameters['cx'], calibration.parameters['cy']])
        center = np.asarray(center, dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError('valid_center_px must be finite [x,y]')
        distance = np.minimum(distance, domain['valid_radius_px'] - np.linalg.norm(pixels - center, axis=1))
    far_outside = (distance < -margin) | outside_model
    result['metrics']['outside_count'] = int(((distance < 0) | outside_model).sum())
    result['metrics']['far_outside_count'] = int(far_outside.sum())
    result['metrics']['outside_model_count'] = int(outside_model.sum())
    if far_outside.any():
        result.update(label='true', reason='all_joints_outside' if far_outside.all() else 'part_of_hand_outside')
    elif np.any(distance <= margin):
        result['reason'] = 'near_image_boundary'
    else:
        result.update(label='false', reason='all_joints_inside')
    return result
