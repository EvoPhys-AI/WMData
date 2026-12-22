import cupy as cp
import numpy as np
from .arithmetic import *

class ExtremaEvidence:

    def entropy(self, image):
        count = self.kernels.gray_histogram(cp.ascontiguousarray(image)).astype(cp.float64)
        probability = count / image.size
        return -(probability * cp.log2(cp.maximum(count, 1) / image.size)).sum()

    def screen_values(self, image):
        c = self.rgb_config
        value = image.astype(cp.float32)
        luminance = gray(image)
        coarse = coarse_mean(luminance, c['coarse_max_side'])
        gradient = cp.concatenate([cp.abs(cp.diff(luminance, axis=1)).ravel(), cp.abs(cp.diff(luminance, axis=0)).ravel()])
        quantiles = screen_percentiles(luminance)
        metrics = {'black_fraction': cp.all(value <= c['black_channel_ceiling'], axis=2).mean(), 'white_fraction': cp.all(value >= c['white_channel_floor'], axis=2).mean(), 'luma_std': double(luminance.std()), 'entropy': self.entropy(luminance), 'edge_fraction': (gradient >= c['edge_gradient_threshold']).mean(), 'dynamic_range': double(quantiles[1] - quantiles[0]), 'tile_mean_std': double(self.kernels.gray_tile_means(luminance).std()), 'coarse_luma_mean': double(coarse.mean()), 'coarse_entropy': self.entropy(coarse), 'coarse_dark_coverage': (coarse <= c['dark_luma_ceiling']).mean(), 'coarse_bright_coverage': (coarse >= c['bright_luma_floor']).mean(), 'coarse_laplacian_var': laplacian_variance(coarse), 'coarse_edge_fraction': edge_fraction(coarse, c['coarse_edge_gradient_threshold'])}
        return metrics

    def native_audit(self, image):
        c = self.rgb_config
        value = image.astype(cp.float32)
        luminance = gray(image)
        medians = cp.stack([cp.median(tile) for tile in tiles(luminance, c['audit_tile_grid'])]).astype(cp.float32)
        structure = coarse_mean(coarse_mean(luminance, c['audit_max_side']), c['analysis_max_side'])
        laplacian = laplacian_variance(structure)
        edges = edge_fraction(structure, c['audit_scene_edge_gradient_threshold'])
        scene = (laplacian >= c['audit_scene_laplacian_var_min']) & (laplacian <= c['audit_scene_laplacian_var_max']) & (edges >= c['audit_scene_edge_fraction_min']) & (edges <= c['audit_scene_edge_fraction_max'])
        return host_values({'native_black_fraction': cp.all(value <= c['black_channel_ceiling'], axis=2).mean(), 'native_white_fraction': cp.all(value >= c['white_channel_floor'], axis=2).mean(), 'native_dark_tile_fraction': (medians <= c['dark_luma_ceiling']).mean(), 'native_bright_tile_fraction': (medians >= c['bright_luma_floor']).mean(), 'audit_laplacian_var': laplacian, 'audit_edge_fraction': edges, 'audit_scene_structure': scene})
