"""Opt-in real CUDA adapter and publication parity on synthetic WMData packages."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('WMDATA_RUN_CUDA') != '1',
    reason='set WMDATA_RUN_CUDA=1 on an idle NVIDIA GPU with the gpu extra')

from wmdata_checks.catalog import CHECKS
from wmdata_checks.runtime import evaluate
from wmdata_checks.vision import evaluate_vision, FIELDS
from wmdata_qc_review.common import PackageReader

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('atomic_hand_controls', ROOT/'operators/checks/tests/hand/build_hand_examples.py')
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)


@pytest.fixture
def cuda_source(quality_source):
    """The Core fixture is 32x24, below this GPU's NVDEC minimum; use 128x96."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, helper = quality_source
    video = source/'data/rgb/video.mp4'
    resized = video.with_name('resized.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-vf', 'scale=128:96',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-g', '1', str(resized)], check=True)
    resized.replace(video)
    metadata = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_streams', '-show_frames', '-of', 'json', str(video)]))
    s = metadata['streams'][0]
    files = pq.read_table(source/'meta/files.parquet').to_pylist()
    for f in files:
        if f['file_id'] == 1:
            f.update(video_width=128, video_height=96,
                video_time_base_num=int(s['time_base'].split('/')[0]), video_time_base_den=int(s['time_base'].split('/')[1]))
    pq.write_table(pa.Table.from_pylist(files), source/'meta/files.parquet')
    extents = pq.read_table(source/'meta/extents.parquet').to_pylist()
    for e in extents:
        if e['file_id'] == 1:
            e['video_frame_pts'] = [int(f['pts']) for f in metadata['frames']]
    pq.write_table(pa.Table.from_pylist(extents), source/'meta/extents.parquet')
    helper._refresh_file_metadata(source, 1, video)
    calibration = source/'data/camera_calibration/pinhole.parquet'
    for key, value in [('image_width', 128), ('image_height', 96), ('fx', 80.), ('fy', 80.), ('cx', 63.5), ('cy', 47.5)]:
        helper._replace_column(calibration, key, [value])
    helper._refresh_file_metadata(source, 5, calibration)
    return source


def semantic(results):
    return [(r.operator_id, r.target, r.rows, r.support_ids, r.instance_id) for r in results]


@pytest.mark.parametrize('ids', [[name] for name in FIELDS] + [list(FIELDS)])
def test_visual_single_and_fused_parity(cuda_source, ids):
    source = cuda_source
    cpu, cpu_diag = evaluate_vision(PackageReader(source), ids, {})
    cuda, cuda_diag = evaluate_vision(PackageReader(source), ids, {}, backend='cuda')
    assert semantic(cuda) == semantic(cpu)
    assert [d['intervals'] for d in cuda_diag] == [d['intervals'] for d in cpu_diag]


def test_overexposure_cuda_does_not_compute_other_feature_groups(cuda_source, monkeypatch):
    from wmdata_checks.vision._shared.cuda.extrema import ExtremaEvidence
    source = cuda_source
    def forbidden(*a, **kw): pytest.fail('unselected feature group')
    monkeypatch.setattr(ExtremaEvidence, 'screen_values', forbidden)
    result, _ = evaluate_vision(PackageReader(source), ['overexposure'], {}, backend='cuda')
    assert len(result) == 1


@pytest.mark.parametrize('case', controls.make_cases(), ids=lambda c: c['case_id'])
def test_atomic_hand_controls_match_cpu(case):
    from wmdata_checks.hand import evaluate_hand
    streams = [dict(e['stream'], sample_count=len(e['rows'])) for e in case['inputs']]
    data = {e['stream']['stream_id']: e['rows'] for e in case['inputs']}
    reader = SimpleNamespace(streams=streams,
        provenance=list({e['provenance']['provenance_id']: e['provenance'] for e in case['inputs']}.values()),
        extents=[{'stream_id': s['stream_id'], 'file_id': s['stream_id']} for s in streams],
        files_by_id={s['stream_id']: {'content_type': 'hand'} for s in streams},
        component=lambda sid, _: SimpleNamespace(to_pylist=lambda: data[sid]))
    config = {'hand': case.get('configuration', {})}
    ids = ['hand_unavailable', 'hand_motion', 'hand_bone', 'wrist_consistency']
    cpu, _ = evaluate_hand(reader, ids, config)
    cuda, _ = evaluate_hand(reader, ids, config, backend='cuda')
    assert semantic(cuda) == semantic(cpu)


def test_multiple_rgb_streams_keep_independent_temporal_state(cuda_source):
    source = cuda_source
    reader = PackageReader(source)
    original = next(s for s in reader.streams if s['schema_id'] == 'rgb/frames@v1')
    second = dict(original, stream_id='rgb-second')
    reader.streams = [*reader.streams, second]
    reader.streams_by_id = {s['stream_id']: s for s in reader.streams}
    reader.extents = [*reader.extents, *(dict(e, stream_id='rgb-second') for e in reader.extents if e['stream_id'] == original['stream_id'])]
    cpu, _ = evaluate_vision(reader, list(FIELDS), {})
    cuda, _ = evaluate_vision(reader, list(FIELDS), {}, backend='cuda')
    assert semantic(cuda) == semantic(cpu)


def test_full_atomic_publication_and_gpu_receipt(cuda_source, tmp_path):
    from wmdata_checks.publication import produce, validate, source_snapshot
    from wmdata_operator_support.package import rows_for
    source = cuda_source
    ids = list(CHECKS)
    before = source_snapshot(PackageReader(source))
    cpu, _, _ = evaluate(PackageReader(source), {'operators': ids})
    receipt = produce(source, tmp_path/'cuda', 'cuda-v1', tmp_path/'work', {'operators': ids, 'backend': 'cuda'})
    reader = PackageReader(tmp_path/'cuda')
    actual = {(e['operator_id'], e['binding']['target_stream_id'], e['binding']['instance_id']):
        rows_for(reader, reader.streams_by_id[e['stream_id']]) for e in receipt['results']}
    expected = {(r.operator_id, r.target['stream_id'], r.instance_id): r.rows for r in cpu}
    assert actual == expected
    assert source_snapshot(PackageReader(source)) == before
    assert receipt['execution']['pixels'] == 'nvdec_cuda'
    assert receipt['execution']['hand_geometry'] == 'cuda_fp64'
    assert validate(source, tmp_path/'cuda')['status'] == 'pass'
