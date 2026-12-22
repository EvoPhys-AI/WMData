DETECTOR_CONFIG = {
    "analysis_max_side": 192,
    "coarse_max_side": 32,
    "black_channel_ceiling": 32,
    "white_channel_floor": 223,
    # The coarse pass deliberately uses luminance rather than channel
    # extrema.  This catches a dark/bright surface covering most of the view
    # even when its pixels are grey, while the spatial tests below protect
    # ordinary dark scenes and whiteboards.
    "dark_luma_ceiling": 96.0,
    "bright_luma_floor": 192.0,
    "low_information_dark_coverage_min": 0.65,
    "low_information_bright_coverage_min": 0.50,
    "low_information_luma_mean_min": 30.0,
    "low_information_luma_mean_max": 80.0,
    "low_information_bright_mean_min": 145.0,
    "low_information_bright_mean_max": 245.0,
    "low_information_laplacian_var_max": 180.0,
    "low_information_coarse_edge_fraction_max": 0.12,
    "coarse_edge_gradient_threshold": 12.0,
    "true_extreme_fraction": 0.95,
    "candidate_extreme_fraction": 0.90,
    "true_luma_std_max": 6.0,
    "true_entropy_max": 2.20,
    "true_edge_fraction_max": 0.003,
    "true_dynamic_range_max": 24.0,
    "true_tile_mean_std_max": 4.0,
    "candidate_luma_std_max": 16.0,
    "candidate_entropy_max": 3.20,
    "candidate_edge_fraction_max": 0.015,
    "candidate_dynamic_range_max": 56.0,
    "edge_gradient_threshold": 40.0,
    "stripe_true_score": 0.84,
    "stripe_unknown_score": 0.70,
    # A chromatic profile is retained only when most pixels in each candidate
    # row/column agree with the collapsed profile.  This prevents ordinary
    # scene colour gradients from becoming stripe candidates.
    "stripe_profile_coverage_min": 0.70,
    "stripe_profile_residual_max": 32.0,
    # Do not let amplitude/periodicity/coherence reach the review threshold
    # without any actual band transition.  At the 192-pixel analysis scale,
    # 0.02 requires roughly three to four strong row/column boundaries.
    "stripe_boundary_fraction_min": 0.02,
    # Scanline corruption is different from a few broad chromatic bands: the
    # damaged rows are dense and irregular, but their luminance changes are
    # coherent across almost the whole image width (or height).  These
    # thresholds are intentionally much stricter than a single horizontal
    # scene boundary.
    "scanline_true_score": 0.78,
    "scanline_unknown_score": 0.60,
    "scanline_gradient_threshold": 12.0,
    "scanline_coherence_ratio": 1.5,
    "scanline_anisotropy_offset": 2.5,
    "scanline_anisotropy_scale": 5.0,
    "scanline_gradient_offset": 10.0,
    "scanline_gradient_scale": 25.0,
    "scanline_coherent_fraction_scale": 0.25,
    "audit_max_side": 768,
    "audit_tile_grid": 8,
    "candidate_black_fraction_min": 0.01,
    "candidate_white_fraction_min": 0.01,
    "candidate_dark_tile_fraction_min": 0.85,
    "candidate_bright_tile_fraction_min": 0.85,
    "audit_scene_edge_gradient_threshold": 12.0,
    "audit_scene_edge_fraction_min": 0.015,
    "audit_scene_edge_fraction_max": 0.10,
    "audit_scene_laplacian_var_min": 20.0,
    "audit_scene_laplacian_var_max": 180.0,
}

