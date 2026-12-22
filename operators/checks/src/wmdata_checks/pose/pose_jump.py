"""Find single steps where the camera pose jumps, from the pose Stream alone.

A step runs between consecutive changing samples: a pose9 repeated exactly is
held, so its time belongs to the next change and a catch-up is measured over
the whole hold. Translation and rotation are judged separately; a step hits
when either one is large, far above its local baseline and above its quieter
neighbour. Two corrections then remove real fast head turns.
"""
from __future__ import annotations

import math

import numpy as np

from wmdata_qc_review.common import pose9_to_matrix

DEFAULTS = dict(continuity_floor_ms=100.0, gap_factor=1.8,
                min_translation_m=0.03, min_rotation_deg=5.0,
                baseline_ratio=5.0, baseline_window_ms=250.0, min_baseline_steps=4,
                neighbor_ratio=3.0, sustained_ratio=0.5, sustained_window_ms=200.0,
                rotation_only_neighbor_ratio=2.0)
# Review flags on an event, not part of the hit decision.
START_WINDOW_NS = 6_000_000_000
RETURN_WINDOW_NS = 1_000_000_000
RETURN_RATIO = 0.5


def parameters(config):
    if not isinstance(config, dict) or set(config) - DEFAULTS.keys():
        raise ValueError('Unknown pose_jump configuration keys')
    c = {**DEFAULTS, **config}
    for key, value in c.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid finite parameter: ' + key)
    if type(c['min_baseline_steps']) is not int:
        raise ValueError('min_baseline_steps must be integer')
    return c


def _steps(rows, c):
    """Fold held samples, then measure every step between changing samples."""
    times = np.asarray([row['timestamp_ns'] for row in rows], dtype=np.int64)
    valid = np.asarray([row['status'] == 'valid' for row in rows], dtype=bool)
    pose = np.full((len(rows), 9), np.nan)
    for i in np.flatnonzero(valid):
        pose[i] = rows[i]['pose9']
    held = np.zeros(len(rows), dtype=bool)
    held[1:] = valid[1:] & valid[:-1] & (pose[1:] == pose[:-1]).all(axis=1)
    changing = np.flatnonzero(valid & ~held)
    if len(changing) < 2:
        return None
    transforms = np.stack([pose9_to_matrix(pose[i]) for i in changing])
    position, rotation = transforms[:, :3, 3], transforms[:, :3, :3]
    delta = np.diff(times)
    median = float(np.median(delta))
    limit = max(c['continuity_floor_ms'] * 1e6, median * c['gap_factor'])
    # The step spans several samples after a hold; each of them must be continuous.
    failed = np.concatenate([[0], np.cumsum(~valid)])
    gaps = np.concatenate([[0], np.cumsum(delta > limit)])
    a, b = changing[:-1], changing[1:]
    broken = (failed[b + 1] != failed[a]) | (gaps[b] != gaps[a])
    trans = np.linalg.norm(np.diff(position, axis=0), axis=1)
    trace = np.einsum('nji,nji->n', rotation[:-1], rotation[1:])
    rot = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    trans[broken] = np.nan
    rot[broken] = np.nan
    seconds = (times[b] - times[a]) / 1e9
    # The window is a step count from the sample rate, so held data keeps enough baseline steps.
    radius = max(2, int(round(c['baseline_window_ms'] * 1e6 / median)))
    return dict(times=times, valid=valid, changing=changing, start=times[a], end=times[b], seconds=seconds,
                trans=trans, rot=rot, v=trans / seconds, w=rot / seconds, position=position, rotation=rotation,
                radius=radius)


def _baseline_sizes(finite, radius):
    """Count usable steps within radius on either side, without self and both neighbours."""
    count = len(finite)
    total = np.concatenate([[0], np.cumsum(finite)])
    index = np.arange(count)
    around = total[np.minimum(index + radius + 1, count)] - total[np.maximum(index - radius, 0)]
    near = total[np.minimum(index + 2, count)] - total[np.maximum(index - 1, 0)]
    return around - near


def _baseline(speed, i, radius):
    # An isolated spike has an entry and an exit step; neither should normalize the other.
    chosen = [j for j in range(max(0, i - radius), min(len(speed), i + radius + 1))
              if abs(j - i) > 1 and np.isfinite(speed[j])]
    return float(np.median(speed[chosen]))


def _neighbors(speed):
    before = np.concatenate([[np.nan], speed[:-1]])
    after = np.concatenate([speed[1:], [np.nan]])
    return np.fmin(before, after), np.fmax(before, after)


def _sustained(speed, s, i, c):
    """Correction 1: fast motion carrying on beside the step is real, the quiet side only biased the baseline."""
    reach = int(c['sustained_window_ms'] * 1e6)
    start, end = s['start'], s['end']
    after = speed[np.searchsorted(start, end[i], side='left'):np.searchsorted(start, end[i] + reach, side='left')]
    before = speed[np.searchsorted(end, start[i] - reach, side='right'):np.searchsorted(end, start[i], side='right')]
    return any(np.isfinite(side).any() and np.nanmedian(side) >= c['sustained_ratio'] * speed[i]
               for side in (after, before))


def _ratio(value, reference):
    return float(value / reference) if reference > 0 else None


def _angle(a, b):
    return math.degrees(math.acos(float(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def _returns(s, i, translated, hits):
    """A later hit brings the pose back near where it was before this one."""
    for j in hits[hits > i]:
        if s['end'][j] - s['end'][i] > RETURN_WINDOW_NS:
            break
        if translated[i]:
            back = float(np.linalg.norm(s['position'][j + 1] - s['position'][i])) < RETURN_RATIO * s['trans'][i]
        else:
            back = _angle(s['rotation'][i], s['rotation'][j + 1]) < RETURN_RATIO * s['rot'][i]
        if back:
            return True
    return False


def _detect(s, c, judged):
    """Return per-step hit masks for translation and rotation, with the ratios behind each hit."""
    v, w = s['v'], s['w']
    with np.errstate(invalid='ignore'):
        v_low, _ = _neighbors(v)
        w_low, w_high = _neighbors(w)
        translated = judged & (s['trans'] >= c['min_translation_m']) & (v >= c['neighbor_ratio'] * v_low)
        rotated = judged & (s['rot'] >= c['min_rotation_deg']) & (w >= c['neighbor_ratio'] * w_low)
    ratios = {}
    for i in np.flatnonzero(translated | rotated):
        v_base, w_base = _baseline(v, i, s['radius']), _baseline(w, i, s['radius'])
        translated[i] &= bool(v[i] >= c['baseline_ratio'] * v_base)
        rotated[i] &= bool(w[i] >= c['baseline_ratio'] * w_base)
        if translated[i] or rotated[i]:
            speed = v if translated[i] else w
            if _sustained(speed, s, i, c):
                translated[i] = rotated[i] = False
            # Correction 2: a rotation-only hit must clear both neighbours. At 15 Hz a real
            # turn reaches 8-10 degrees per frame and pose lags the image by one frame.
            elif not translated[i] and not w[i] >= c['rotation_only_neighbor_ratio'] * w_high[i]:
                rotated[i] = False
            else:
                base, low = (v_base, v_low[i]) if translated[i] else (w_base, w_low[i])
                ratios[int(i)] = (_ratio(speed[i], base), _ratio(speed[i], low))
    return translated, rotated, ratios


def assess(rows, c):
    """Return one label per source sample and the review evidence for this Stream."""
    if any(row['status'] not in ('valid', 'fail') for row in rows):
        raise ValueError('Invalid pose status')
    labels = np.full(len(rows), 'unknown', dtype=object)
    empty = dict(status='insufficient_pose_samples', events=[], summary=dict(
        event_count=0, duration_s=0.0, unknown_fraction=1.0, unknown_gap_fraction=1.0, unknown_baseline_fraction=0.0))
    if len(rows) < 2:
        return labels.tolist(), empty
    s = _steps(rows, c)
    duration = (rows[-1]['timestamp_ns'] - rows[0]['timestamp_ns']) / 1e9
    if s is None:
        return labels.tolist(), {**empty, 'summary': {**empty['summary'], 'duration_s': duration}}
    continuous = np.isfinite(s['trans'])
    judged = continuous & (_baseline_sizes(continuous, s['radius']) >= c['min_baseline_steps'])
    translated, rotated, ratios = _detect(s, c, judged)
    hits = np.flatnonzero(translated | rotated)
    # Every sample belongs to the step ending at it or at the next change, so a held
    # sample shares its step's evidence; only the sample showing the new pose can be true.
    changing = s['changing']
    owner = np.searchsorted(changing, np.arange(len(rows))) - 1
    inside = s['valid'] & (owner >= 0) & (owner < len(judged))
    labels[inside & judged[np.clip(owner, 0, len(judged) - 1)]] = 'false'
    labels[changing[hits + 1]] = 'true'
    first = rows[0]['timestamp_ns']
    events = []
    for i in hits:
        baseline_ratio, neighbor_ratio = ratios[int(i)]
        events.append(dict(
            start_timestamp_ns=int(s['start'][i]), end_timestamp_ns=int(s['end'][i]),
            d_cm=float(s['trans'][i] * 100), r_deg=float(s['rot'][i]),
            trigger='both' if translated[i] and rotated[i] else 'translation' if translated[i] else 'rotation',
            baseline_ratio=baseline_ratio, neighbor_ratio=neighbor_ratio,
            after_gap=bool(i > 0 and not continuous[i - 1]),
            in_first_6s=bool(s['end'][i] - first < START_WINDOW_NS),
            returns=_returns(s, i, translated, hits)))
    gap = float(s['seconds'][~continuous].sum()) / duration
    baseline = float(s['seconds'][continuous & ~judged].sum()) / duration
    return labels.tolist(), dict(status='assessed', events=events, summary=dict(
        event_count=len(events), duration_s=duration, unknown_fraction=gap + baseline,
        unknown_gap_fraction=gap, unknown_baseline_fraction=baseline))
