import numpy as np
from . import support as run
from .support import classify_frame

def test_structureless_black_and_white_are_true_without_temporal_context():
    black = classify_frame(np.zeros((48, 64, 3), dtype=np.uint8))
    white = classify_frame(np.full((48, 64, 3), 255, dtype=np.uint8))
    assert black.near_black_exception == "true"
    assert black.near_white_exception == "false"
    assert white.near_white_exception == "true"
    assert white.near_black_exception == "false"

def test_structured_bright_frame_is_not_white_exception():
    image = np.full((96, 128, 3), 250, dtype=np.uint8)
    image[30:36, 10:118] = (20, 20, 20)
    decision = classify_frame(image)
    assert decision.near_white_exception == "false"

def test_dark_structured_frame_is_not_black_exception():
    image = np.full((96, 128, 3), 12, dtype=np.uint8)
    image[20:70, 25:100] = (42, 42, 42)
    decision = classify_frame(image)
    assert decision.near_black_exception == "false"

def test_dark_low_information_surface_without_extreme_pixels_is_false():
    rows, columns = np.indices((96, 128))
    gray = 48.0 + 7.0 * np.sin(columns / 13.0) + 4.0 * np.sin(rows / 17.0)
    image = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    decision = classify_frame(image)
    assert decision.near_black_exception == "false"
    assert decision.features["native_black_fraction"] < run.DETECTOR_CONFIG[
        "candidate_black_fraction_min"]

def test_native_resolution_audit_returns_structured_candidate_to_false():
    rows, columns = np.indices((96, 128))
    gray = 48.0 + 7.0 * np.sin(columns / 13.0) + 4.0 * np.sin(rows / 17.0)
    image = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    image[:1, :] = 0
    decision = classify_frame(image)
    assert decision.near_black_exception == "false"
    assert decision.features["audit_scene_structure"] == 1.0

def test_native_extreme_candidate_remains_unknown_after_audit():
    rng = np.random.default_rng(0)
    image = np.full((96, 128, 3), 48, dtype=np.uint8)
    indices = rng.choice(image.shape[0] * image.shape[1], round(image.shape[0] * image.shape[1] * 0.01),
                         replace=False)
    image.reshape(-1, 3)[indices] = 0
    assert classify_frame(image).near_black_exception == "unknown"

def test_bright_structured_whiteboard_is_not_white_exception():
    image = np.full((96, 128, 3), 248, dtype=np.uint8)
    image[18:22, 8:120] = (35, 35, 35)
    image[42:46, 8:120] = (25, 25, 25)
    image[22:42, 30:34] = (220, 40, 40)
    image[22:42, 72:76] = (40, 80, 220)
    decision = classify_frame(image)
    assert decision.near_white_exception == "false"

def test_single_periodic_stripe_signal_is_unknown():
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]], dtype=np.uint8)
    image = np.vstack([np.tile(colors[index % len(colors)], (8, 160, 1)) for index in range(16)])
    decision = classify_frame(image)
    assert decision.color_stripe_exception == "unknown"
    assert decision.features["stripe_boundary_fraction"] >= run.DETECTOR_CONFIG[
        "stripe_boundary_fraction_min"]

def test_smooth_periodic_chroma_profile_without_band_boundaries_is_false():
    # A smooth, full-frame colour gradient can saturate periodicity and
    # coherence while fitting the collapsed profile perfectly.  It is not a
    # stripe corruption unless the profile contains repeated strong edges.
    columns = np.arange(128, dtype=np.float32)
    wave = 70.0 * np.sin(2.0 * np.pi * columns / 64.0)
    profile = np.stack((128.0 + wave, 128.0 - wave,
                        np.full_like(wave, 128.0)), axis=1)
    image = np.repeat(profile[None, :, :], 96, axis=0)
    image = np.clip(image, 0, 255).astype(np.uint8)
    decision = classify_frame(image)
    assert decision.features["stripe_score"] >= run.DETECTOR_CONFIG[
        "stripe_unknown_score"]
    assert decision.features["stripe_profile_coverage"] >= run.DETECTOR_CONFIG[
        "stripe_profile_coverage_min"]
    assert decision.features["stripe_boundary_fraction"] < run.DETECTOR_CONFIG[
        "stripe_boundary_fraction_min"]
    assert decision.features["scanline_score"] < run.DETECTOR_CONFIG[
        "scanline_unknown_score"]
    assert decision.color_stripe_exception == "false"

def test_periodic_scene_colour_profile_without_full_frame_bands_is_false():
    # A scene can have a periodic colour profile after averaging columns while
    # retaining substantial within-column variation.  Most pixels must agree
    # with the collapsed profile before the detector retains it.
    rng = np.random.default_rng(0)
    image = np.zeros((96, 128, 3), dtype=np.float32)
    colors = np.array([[70, 130, 190], [190, 130, 70]], dtype=np.float32)
    for column in range(image.shape[1]):
        image[:, column] = colors[(column // 16) % 2]
    image += rng.normal(0.0, 20.0, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    decision = classify_frame(image)
    assert decision.color_stripe_exception == "false"
    assert decision.features["stripe_score"] >= run.DETECTOR_CONFIG["stripe_unknown_score"]
    assert decision.features["stripe_profile_coverage"] < run.DETECTOR_CONFIG[
        "stripe_profile_coverage_min"]

def test_single_scanline_signal_is_true():
    # A damaged encoder can produce unrelated colour values that are constant
    # across each row.  It is not necessarily periodic enough for the older
    # chromatic-band score, but its row-wise scanline structure is unambiguous.
    rng = np.random.default_rng(0)
    row_colours = rng.integers(0, 256, size=(96, 3), dtype=np.uint8)
    image = np.repeat(row_colours[:, None, :], 160, axis=1)
    assert classify_frame(image).color_stripe_exception == "true"

def test_agreeing_periodic_and_scanline_signals_are_true():
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]], dtype=np.uint8)
    image = np.vstack([np.tile(colors[index % len(colors)], (4, 160, 1)) for index in range(24)])
    assert classify_frame(image).color_stripe_exception == "true"

def test_frame_labels_are_not_promoted_by_neighbouring_frames():
    usable = np.full((96, 128, 3), 42, dtype=np.uint8)
    usable[20:70, 25:100] = (90, 90, 90)
    black = np.zeros((96, 128, 3), dtype=np.uint8)
    assert classify_frame(black).near_black_exception == "true"
    assert classify_frame(usable).near_black_exception == "false"
