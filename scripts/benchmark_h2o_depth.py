"""Compare bounded H2O depth storage candidates without publishing a Dataset.

Requires the installed wmdata-h2o converter. Input: one camera's uint16-mm PNG
directory. Output: a new experiment directory. Native uint16 is a prototype,
not a registered WMData storage format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from wmdata_h2o.adapter import cfr_timestamp, write_depth
from wmdata_standard.depth import iter_depth_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-depth', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, choices=range(1, 65), default=32)
    args = parser.parse_args()
    paths = sorted(args.source_depth.glob('*.png'))[:args.limit]
    if not paths or sum(p.stat().st_size for p in paths) > 2 * 1024**3:
        parser.error('need 1-64 PNG frames with at most 2 GiB total source bytes')
    with Image.open(paths[0]) as image:
        width, height = image.size
    if len(paths) * height * width * 2 > 512 * 1024**2:
        parser.error('native reference arrays exceed the 512 MiB experiment budget')
    args.output.mkdir(parents=True, exist_ok=False)
    pa.set_cpu_count(2)
    inputs = [{'name':p.name, 'bytes':p.stat().st_size,
               'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    native = []
    for path in paths:
        with Image.open(path) as image:
            native.append(np.array(image, dtype=np.uint16))
    report = {'scope':'one H2O camera; local warm cache; one timing run; not full-data throughput',
              'source':str(args.source_depth.resolve()), 'inputs':inputs,
              'frames':len(paths), 'width':width, 'height':height,
              'source_bytes':sum(x['bytes'] for x in inputs),
              'versions':{'pyarrow':pa.__version__, 'numpy':np.__version__}, 'cases':[]}

    def save(row=None):
        if row is not None:
            report['cases'].append(row)
            print(json.dumps(row), flush=True)
        (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')

    save()
    writer = pq.ParquetWriter
    for name, level, split in [('current-zstd3',3,False), ('zstd9',9,False),
                                ('bss-zstd3',3,True), ('bss-zstd9',9,True)]:
        destination = args.output/(name+'.parquet')

        def experimental_writer(*positional, **options):
            if split:
                options['use_dictionary'] = ['status','fail_reason','valid_mask.list.element.list.element']
                options['use_byte_stream_split'] = ['depth_m.list.element.list.element']
            return writer(*positional, **options)

        start = time.perf_counter()
        # The temporary wrapper changes only the experimental Parquet encoding.
        with patch('wmdata_h2o.adapter.pq.ParquetWriter', experimental_writer):
            groups = write_depth(paths, destination, width, height, compression_level=level)
        write_seconds = time.perf_counter()-start
        start = time.perf_counter()
        count = 0
        for index, frame in enumerate(iter_depth_frames(destination)):
            depth = frame.depth_m.values.flatten().to_numpy().reshape(height,width)
            valid = frame.valid_mask.values.flatten().to_numpy().reshape(height,width)
            np.testing.assert_array_equal(depth, native[index].astype(np.float32)/np.float32(1000))
            np.testing.assert_array_equal(valid, (native[index]!=0).astype(np.uint8))
            assert frame.timestamp_ns == cfr_timestamp(int(paths[index].stem))
            count += 1
        assert count == len(paths)
        scan_seconds = time.perf_counter()-start
        random_seconds = []
        for index in sorted({0, len(paths)//2, len(paths)-1}):
            start = time.perf_counter()
            pf = pq.ParquetFile(destination)
            row = pf.read_row_group(index//8).slice(index%8,1)
            depth = row['depth_m'][0].values.flatten().to_numpy().reshape(height,width)
            np.testing.assert_array_equal(depth, native[index].astype(np.float32)/np.float32(1000))
            random_seconds.append(time.perf_counter()-start)
        size = destination.stat().st_size
        save({'case':name, 'compatible_with_current_profile':True, 'bytes':size,
              'ratio_to_source':size/report['source_bytes'], 'write_including_png_read_seconds':write_seconds,
              'validated_scan_seconds':scan_seconds, 'random_frame_read_seconds':random_seconds,
              'row_groups':groups, 'depth_and_mask_equal':True,
              'depth_encoding':pq.ParquetFile(destination).metadata.row_group(0).column(1).encodings})

    start = time.perf_counter()
    compact = args.output/'experimental-native-u16'
    compact.mkdir()
    codec = pa.Codec('zstd', compression_level=9)
    metadata = {'experimental_only':True, 'dtype':'<u2', 'shape':[height,width],
                'scale_to_m':0.001, 'invalid_code':0, 'shuffle_bytes':2,
                'compression':'zstd9', 'frames':[]}
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            codes = np.asarray(image, dtype='<u2')
        shuffled = np.frombuffer(codes.tobytes(),dtype=np.uint8).reshape(-1,2).T.copy().tobytes()
        filename = f'{index:06d}.zst'
        (compact/filename).write_bytes(codec.compress(shuffled).to_pybytes())
        metadata['frames'].append({'file':filename, 'timestamp_ns':cfr_timestamp(int(path.stem))})
    (compact/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    write_seconds = time.perf_counter()-start
    start = time.perf_counter()
    for index in range(len(paths)):
        shuffled = codec.decompress((compact/f'{index:06d}.zst').read_bytes(),height*width*2).to_pybytes()
        raw = np.frombuffer(shuffled,dtype=np.uint8).reshape(2,-1).T.copy().tobytes()
        codes = np.frombuffer(raw,dtype='<u2').reshape(height,width)
        np.testing.assert_array_equal(codes,native[index])
    size = sum(p.stat().st_size for p in compact.iterdir())
    save({'case':'experimental-native-u16-shuffle-zstd9', 'compatible_with_current_profile':False,
          'bytes':size, 'ratio_to_source':size/report['source_bytes'],
          'write_including_png_read_seconds':write_seconds,
          'validated_scan_seconds':time.perf_counter()-start, 'source_codes_equal':True,
          'requires_new_profile_reader_validator':True})


if __name__ == '__main__':
    main()
