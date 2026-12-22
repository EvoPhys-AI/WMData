"""Bounded experimental uint16 Parquet comparison; outputs are not WMData profiles."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image, __version__ as pillow_version
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from wmdata_h2o.adapter import cfr_timestamp, write_depth

DEPTH_PATH = 'depth_mm.list.element.list.element'
MASK_PATH = 'valid_mask.list.element.list.element'
SCHEMA = pa.schema([
    ('timestamp_ns', pa.int64()), ('depth_mm', pa.list_(pa.list_(pa.uint16()))),
    ('valid_mask', pa.list_(pa.list_(pa.uint8()))), ('status', pa.string()), ('fail_reason', pa.string()),
])

def raster(values, leaf):
    n, h, w = values.shape
    inner = pa.ListArray.from_arrays(pa.array(np.arange(n*h+1)*w, type=pa.int32()), pa.array(values.ravel(), type=leaf))
    return pa.ListArray.from_arrays(pa.array(np.arange(n+1)*h, type=pa.int32()), inner)

def array(row, field):
    return row[field][0].values.flatten().to_numpy()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-depth', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=range(1,65), default=32)
    args = parser.parse_args()
    paths = sorted(args.source_depth.glob('*.png'))[:args.limit]
    if not paths or sum(p.stat().st_size for p in paths) > 2*1024**3:
        parser.error('need 1-64 PNG files within 2 GiB')
    shapes = []
    for path in paths:
        with Image.open(path) as im:
            shapes.append(im.size)
    w,h = shapes[0]
    # Resident references: uint16 source + float32 baseline + uint8 mask.
    if len(set(shapes)) != 1 or len(paths)*w*h*7 > 512*1024**2:
        parser.error('dimensions differ or reference arrays exceed 512 MiB')
    args.output.mkdir(parents=True, exist_ok=False)
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    started = time.monotonic()
    report = {'scope':'32-frame bounded CPU experiment; warm-cache single timing run; candidates are not registered WMData profiles',
              'source':str(args.source_depth.resolve()), 'frames':len(paths), 'shape':[h,w],
              'threads':2, 'reference_array_bytes':len(paths)*w*h*7,
              'versions':{'writer_module':__import__('wmdata_h2o.adapter',fromlist=['x']).__file__,'python':platform.python_version(),'pyarrow':pa.__version__,'numpy':np.__version__,'pillow':pillow_version},
              'inputs':[{'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths], 'cases':[]}
    def save():
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    codes = []
    for p in paths:
        with p.open('rb') as f:
            header = f.read(26)
        if header[:8] != b'\x89PNG\r\n\x1a\n' or header[24:26] != b'\x10\x00':
            raise ValueError(f'{p}: expected grayscale uint16 PNG')
        with Image.open(p) as im:
            codes.append(np.asarray(im,dtype=np.uint16))
    native = np.stack(codes)
    del codes
    reference = native.astype(np.float32)/np.float32(1000)
    mask = (native != 0).astype(np.uint8)
    timestamps = [cfr_timestamp(int(p.stem)) for p in paths]
    all_codes = np.arange(65536,dtype=np.uint16)
    expected = all_codes.astype(np.float32)/np.float32(1000)
    decoded = pc.divide(pc.cast(pa.array(all_codes),pa.float32()),pa.scalar(1000,type=pa.float32())).to_numpy()
    np.testing.assert_array_equal(decoded.view(np.uint32), expected.view(np.uint32))
    exhaustive = {'codes':65536, 'arrow_result_type':str(pc.divide(pc.cast(pa.array(all_codes),pa.float32()),pa.scalar(1000,type=pa.float32())).type),
                  'bitwise_equal':True, 'numpy_float32_sha256':hashlib.sha256(expected.tobytes()).hexdigest(),
                  'arrow_float32_sha256':hashlib.sha256(decoded.tobytes()).hexdigest(),
                  'expression':'Arrow divide(cast(uint16,float32), scalar(1000,float32)); NumPy code.astype(float32)/float32(1000)'}
    (args.output/'exhaustive-float32.json').write_text(json.dumps(exhaustive,indent=2)+'\n')
    report['exhaustive_float32'] = exhaustive
    cases = [('current-float32-zstd3',None,3),('uint16-dictionary-zstd3',None,3),
             ('uint16-delta-zstd3','DELTA_BINARY_PACKED',3),('uint16-delta-zstd9','DELTA_BINARY_PACKED',9),
             ('uint16-bss-zstd9','BYTE_STREAM_SPLIT',9)]
    for name,encoding,level in cases:
        if time.monotonic()-started > 30*60:
            report['stopped']='30 minute stage budget'; save(); break
        destination = args.output/(name+'.parquet')
        case = {'case':name,'compatible_with_current_profile':name.startswith('current'), 'compression_level':level}
        report['cases'].append(case); save()
        try:
            t = time.perf_counter()
            if name.startswith('current'):
                write_depth(paths,destination,w,h,row_group_frames=8,compression_level=3)
            else:
                options = {'compression':'zstd','compression_level':level}
                if encoding:
                    options.update(use_dictionary=False,column_encoding={DEPTH_PATH:encoding})
                with pq.ParquetWriter(destination,SCHEMA,**options) as writer:
                    for start in range(0,len(paths),8):
                        batch = []
                        for p in paths[start:start+8]:
                            with Image.open(p) as im:
                                batch.append(np.asarray(im,dtype=np.uint16))
                        values = np.stack(batch)
                        count = len(batch)
                        table = pa.Table.from_arrays([pa.array(timestamps[start:start+count],type=pa.int64()),raster(values,pa.uint16()),
                            raster((values!=0).astype(np.uint8),pa.uint8()),pa.array(['valid']*count),pa.array([None]*count,type=pa.string())],schema=SCHEMA)
                        writer.write_table(table,row_group_size=count)
            case['write_including_png_read_seconds'] = time.perf_counter()-t
            pf = pq.ParquetFile(destination)
            case['bytes'] = destination.stat().st_size
            case['row_groups'] = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
            case['column_encodings'] = {pf.metadata.schema.column(i).path: list(pf.metadata.row_group(0).column(i).encodings) for i in range(pf.metadata.num_columns)}
            depth_field = 'depth_m' if name.startswith('current') else 'depth_mm'
            def validate(row,index):
                values = array(row,depth_field)
                if depth_field == 'depth_mm':
                    np.testing.assert_array_equal(values,native[index].ravel())
                    values = pc.divide(pc.cast(pa.array(values),pa.float32()),pa.scalar(1000,type=pa.float32())).to_numpy()
                np.testing.assert_array_equal(values.view(np.uint32),reference[index].ravel().view(np.uint32))
                np.testing.assert_array_equal(array(row,'valid_mask'),mask[index].ravel())
                assert row['timestamp_ns'][0].as_py()==timestamps[index]
                assert row['status'][0].as_py()=='valid' and row['fail_reason'][0].as_py() is None
            t = time.perf_counter()
            table = pq.read_table(destination,use_threads=False)
            case['sequential_read_seconds'] = time.perf_counter()-t
            t = time.perf_counter()
            for i in range(len(paths)):
                validate(table.slice(i,1),i)
            case['full_validation_seconds'] = time.perf_counter()-t
            del table
            case['random_frame_read_seconds'] = []
            for i in sorted({0,len(paths)//2,len(paths)-1}):
                t = time.perf_counter()
                row = pq.ParquetFile(destination).read_row_group(i//8,use_threads=False).slice(i%8,1)
                elapsed = time.perf_counter()-t
                validate(row,i)
                case['random_frame_read_seconds'].append({'index':i,'seconds':elapsed})
            case['all_codes_mask_timestamp_status_reason_float32_bits_equal'] = True
            case['status'] = 'passed'
        except Exception as exc:
            case.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        save()
        print(json.dumps(case),flush=True)
    report['elapsed_seconds'] = time.monotonic()-started
    save()

if __name__=='__main__':
    main()
