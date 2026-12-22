def decoder_capabilities(codec):
    import PyNvVideoCodec as nvc
    names = {'h264': 'H264', 'hevc': 'HEVC', 'av1': 'AV1', 'vp8': 'VP8', 'vp9': 'VP9',
             'mpeg1video': 'MPEG1', 'mpeg2video': 'MPEG2', 'mpeg4': 'MPEG4', 'vc1': 'VC1', 'mjpeg': 'JPEG'}
    if codec not in names:
        raise ValueError('unsupported CUDA video codec: ' + codec)
    return nvc.GetDecoderCaps(gpuid=0, codec=getattr(nvc.cudaVideoCodec, names[codec]))

def check_video_headers(reader, stream_id, *, capabilities=None):
    import av
    from wmdata_qc_review.common import safe_package_path
    file_ids = {str(e['file_id']) for e in reader.video_extents(stream_id)}
    for file_id in sorted(file_ids):
        path = safe_package_path(reader.root, reader.files_by_id[file_id]['relative_path'])
        with av.open(str(path)) as header:
            if len(header.streams.video) != 1:
                raise ValueError('CUDA requires exactly one video stream per file')
            c = header.streams.video[0].codec_context
            if c.format is None or c.format.name != 'yuv420p':
                raise ValueError('CUDA requires 8-bit yuv420p video')
            if c.width % 2 or c.height % 2 or min(c.width, c.height) < 8:
                raise ValueError('CUDA requires even video dimensions, each at least 8')
            if c.colorspace not in (2, 5, 6) or c.color_range not in (0, 1):
                raise ValueError('CUDA requires BT.601 or unspecified colorspace and limited or unspecified range')
            if capabilities is not None:
                caps = capabilities(c.name)
                if (not caps['supported'] or not caps['width_min'] <= c.width <= caps['width_max']
                        or not caps['height_min'] <= c.height <= caps['height_max']
                        or ((c.width+15)//16)*((c.height+15)//16) > caps['mb_num_max']):
                    raise ValueError(f'NVDEC does not support {c.name} {c.width}x{c.height} on this device; capabilities={caps}')
