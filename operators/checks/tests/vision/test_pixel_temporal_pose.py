import av
import numpy as np
import pytest
from types import SimpleNamespace
from . import support as v1
from wmdata_checks.vision._shared.temporal import sustained_members
from wmdata_checks.vision.pose_static import edges as pose_edges
from wmdata_checks.vision._shared import parameters as parameter_module
v1.sustained_members=sustained_members
v1.pose_edges=pose_edges

def checks(rgb, config=None):
    return v1.image_checks(av.VideoFrame.from_ndarray(rgb,format='rgb24'),v1.parameters(config or {}))

@pytest.mark.parametrize('size',[(120,160),(480,640),(1080,1920)])
@pytest.mark.parametrize('width',[1,2,4,8,16])
def test_thin_and_thick_scanlines_survive_analysis_scaling(size,width):
    h,w=size
    rgb=np.repeat((((np.arange(h)//width)%2)*255).astype(np.uint8)[:,None,None],w,axis=1)
    rgb=np.repeat(rgb,3,axis=2)
    flags,_,_=checks(rgb)
    assert flags['color_stripe_candidate']=='true'

def test_broad_scene_edge_and_texture_are_not_scanline_faults():
    rng=np.random.default_rng(0)
    for rgb in (rng.integers(25,220,(240,320,3),dtype=np.uint8),np.pad(np.full((120,320,3),180,dtype=np.uint8),((120,0),(0,0),(0,0)))):
        assert checks(rgb)[0]['color_stripe_candidate']=='false'

def test_partial_clipping_detected_while_bright_unclipped_and_single_channel_are_not():
    rgb=np.full((240,320,3),100,dtype=np.uint8);rgb[:120,:160]=255
    flags,metrics,_=checks(rgb)
    assert flags['overexposure_candidate']=='true'

    for value in ([240,240,240],[255,80,80]):
        rgb[:]=value
        assert checks(rgb)[0]['overexposure_candidate']=='false'

def test_tiny_specular_patch_not_global_exposure_fault():
    rgb=np.full((240,320,3),100,dtype=np.uint8);rgb[:6,:8]=255
    assert checks(rgb)[0]['overexposure_candidate']=='false'

@pytest.mark.parametrize('offset',[(0,0),(15,20),(60,80)])
def test_small_local_highlight_is_ignored_unless_sensitive_baseline_is_requested(offset):
    rgb=np.full((480,640,3),100,dtype=np.uint8)
    y,x=offset;rgb[y:y+96,x:x+128]=255
    assert checks(rgb)[0]['overexposure_candidate']=='false'
    assert checks(rgb,{'clip_global_fraction':0.10,'clip_local_enabled':True})[0]['overexposure_candidate']=='true'

@pytest.mark.parametrize('rows,expected',[(9,'false'),(10,'true'),(11,'true')])
def test_area_threshold_includes_ten_percent_without_local_override(rows,expected):
    rgb=np.full((100,200,3),100,dtype=np.uint8);rgb[:rows]=255
    assert checks(rgb)[0]['overexposure_candidate']==expected

def test_duration_members_unknown_and_boundary_are_distinct():
    ts=[i*100_000_000 for i in range(13)]
    values,spans=v1.sustained_members(ts,[None]+[True]*5+[None]+[True]*6,500,'image')
    assert [(s['start_frame'],s['end_frame_exclusive']) for s in spans]==[(0,6),(6,13)]
    assert sum(s['duration_ns'] for s in spans)==1_100_000_000
    assert all(v=='true' for v in values)
    assert v1.sustained_members([0],[None],500,'image')[0]==['unknown']

def test_pose_stationary_and_translation_gate(monkeypatch):
    times=[i*100_000_000 for i in range(10)]
    reader,stream=pose_reader(monkeypatch,poses_at(times))
    assert v1.pose_edges(reader,stream,times,v1.parameters({}))[0]==[None]+[True]*9
    reader,stream=pose_reader(monkeypatch,poses_at(times,[i*.01 for i in range(10)]))
    assert v1.pose_edges(reader,stream,times,v1.parameters({}))[0]==[None]+[False]*9

def test_rotation_gate_does_not_require_translation(monkeypatch):
    times=[0,100_000_000];rows=poses_at(times)
    a=np.deg2rad(2.0)
    rows[1]['pose9']=[0,0,0,np.cos(a),np.sin(a),0,-np.sin(a),np.cos(a),0]
    reader,stream=pose_reader(monkeypatch,rows)
    assert v1.pose_edges(reader,stream,times,v1.parameters({}))[0]==[None,False]

def test_intermediate_pose_failure_is_not_hidden_by_good_endpoints(monkeypatch):
    rows=poses_at([0,50_000_000,100_000_000]);rows[1]['status']='fail'
    reader,stream=pose_reader(monkeypatch,rows)
    assert v1.pose_edges(reader,stream,[0,100_000_000],v1.parameters({}))[0]==[None,None]

def test_motion_burst_does_not_cancel_out_with_equal_endpoints(monkeypatch):
    reader,stream=pose_reader(monkeypatch,poses_at([0,50_000_000,100_000_000],[0,.05,0]))
    assert v1.pose_edges(reader,stream,[0,100_000_000],v1.parameters({}))[0]==[None,False]

def test_pose_no_extrapolation(monkeypatch):
    reader,stream=pose_reader(monkeypatch,poses_at([50_000_000,150_000_000]))
    assert v1.pose_edges(reader,stream,[0,100_000_000,200_000_000],v1.parameters({}))[0]==[None,None,None]

@pytest.mark.parametrize('config',[{'image_mad_max':float('nan')},{'seed':True},{'clip_global_fraction':1.1},{'clip_grid':2.5},{'clip_local_enabled':1},{'clip_local_enabled':'false'}])
def test_invalid_configuration(config):
    with pytest.raises(ValueError):v1.parameters(config)

from wmdata_checks.vision import pose_static
def pose_reader(monkeypatch,poses):
    monkeypatch.setattr(pose_static,'rows_for',lambda *_:poses)
    class Reader:
        streams=[dict(schema_id='camera_pose/pose9@v1',trajectory_index=0,camera_frame_id='cam',stream_id='pose')]
    return Reader(),dict(trajectory_index=0,camera_frame_id='cam')
def poses_at(times,positions=None):
    return [dict(timestamp_ns=t,status='valid',pose9=[(positions or [0]*len(times))[i],0,0,1,0,0,0,1,0]) for i,t in enumerate(times)]
