"""Lossless BF16 latent shards with byte-plane separation and Zstandard."""
import json
from pathlib import Path
import struct
import numpy as np
import torch
import zstandard as zstd
from numcodecs import Blosc,blosc

blosc.set_nthreads(2)
RGB_CODEC=Blosc(cname='zstd',clevel=5,shuffle=Blosc.BITSHUFFLE)


def save_latent_shard(shard, path):
    tensor=shard['latents'].contiguous()
    assert tensor.dtype==torch.bfloat16
    # Compiled bit shuffling keeps RGB storage small without Python byte transposes.
    shuffle='keypoint' not in shard['kind']
    if shuffle:
        payload=RGB_CODEC.encode(tensor.view(torch.uint16).numpy())
    else:
        payload=zstd.ZstdCompressor(level=3).compress(tensor.view(torch.uint8).numpy().tobytes())
    metadata={k:v for k,v in shard.items() if k!='latents'}
    metadata.update(storage='bf16_blosc_v1' if shuffle else 'bf16_zstd_v1',
        shape=list(tensor.shape),shuffle=False)
    header=json.dumps(metadata,separators=(',',':')).encode()
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<Q',len(header)));stream.write(header);stream.write(payload)
    temporary.replace(path)


def load_latent_shard(path):
    with Path(path).open('rb') as stream:
        length=struct.unpack('<Q',stream.read(8))[0]
        metadata=json.loads(stream.read(length))
        payload=stream.read()
    storage=metadata.pop('storage')
    if storage=='bf16_blosc_v1':
        raw=RGB_CODEC.decode(payload)
    elif storage=='bf16_zstd_v1':
        raw=zstd.ZstdDecompressor().decompress(payload)
    else:
        raise ValueError(f'Unsupported latent encoding: {storage}')
    shape=metadata.pop('shape')
    if metadata.pop('shuffle'):
        values=np.frombuffer(raw,np.uint8).reshape(2,-1).T.copy()
        tensor=torch.from_numpy(values).view(torch.bfloat16).reshape(shape)
    else:
        tensor=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(shape)
    metadata['latents']=tensor
    return metadata
