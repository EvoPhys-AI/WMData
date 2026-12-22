"""Independent NVDEC evidence with package-local immutable payload proofs."""
import io
import multiprocessing
import os
from pathlib import Path
import traceback


class VideoWorkerError(RuntimeError):
    """The independent validator cannot continue; its owner must exit."""


class FatalVideoCudaError(VideoWorkerError):
    def __init__(self, message, status):
        self.status = status
        super().__init__(message)


def _statistics():
    return dict(fresh_video_decodes=0, video_byte_proofs=0, payload_byte_proofs=0,
                video_probe_calls=0, snapshot_bytes=0, released_snapshot_bytes=0)


def _prove_snapshot(path, snapshot):
    offset = 0
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if chunk != snapshot[offset:offset + len(chunk)]:
                raise ValueError(f"video bytes differ from immutable input: {path}")
            offset += len(chunk)
    if offset != len(snapshot):
        raise ValueError(f"video length differs from immutable input: {path}")


def _prove_files(source, output):
    with Path(source).open("rb") as original, Path(output).open("rb") as candidate:
        while True:
            left, right = original.read(1024 * 1024), candidate.read(1024 * 1024)
            if left != right:
                raise ValueError(f"source payload changed: {output}")
            if not left:
                return


def _decode_snapshot(snapshot, device):
    import av

    with av.open(io.BytesIO(snapshot)) as container:
        if len(container.streams.video) != 1:
            raise ValueError("NVDEC validation requires exactly one video stream")
        stream = container.streams.video[0]
        codec = stream.codec_context
        metadata = dict(codec_name=codec.name, width=codec.width, height=codec.height,
                        pix_fmt=codec.format.name, time_base=str(stream.time_base))
    accelerator = av.codec.hwaccel.HWAccel(
        "cuda", device=str(device), allow_software_fallback=False, is_hw_owned=True,
        options={"primary_ctx": "0", "current_ctx": "1"})
    frames = []
    with av.open(io.BytesIO(snapshot), hwaccel=accelerator, options={"err_detect": "explode"}) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for frame in container.decode(stream):
            if frame.pts is None or frame.is_corrupt:
                raise ValueError("NVDEC returned a corrupt frame or missing presentation PTS")
            frames.append(dict(pts=int(frame.pts), best_effort_timestamp=int(frame.pts),
                               key_frame=int(frame.key_frame),
                               pict_type=av.video.frame.PictureType(frame.pict_type).name))
        if not stream.codec_context.is_hwaccel:
            raise ValueError("NVDEC validation did not use hardware decoding")
    if not frames:
        raise ValueError("NVDEC returned no decoded video frames")
    return dict(streams=[metadata], frames=frames)


class _PackageEvidence:
    def __init__(self, decoder):
        self.decoder = decoder
        self.entries = {}
        self.stats = _statistics()
        self.active = False

    def begin(self):
        if self.active:
            raise ValueError("a video evidence package is already active")
        self.entries.clear()
        self.stats = _statistics()
        self.active = True

    def end(self):
        self.stats["released_snapshot_bytes"] = self.stats["snapshot_bytes"]
        self.entries.clear()
        self.stats["snapshot_bytes"] = 0
        self.active = False

    def probe(self, key, path):
        self.stats["video_probe_calls"] += 1
        if key not in self.entries:
            snapshot = Path(path).read_bytes()
            evidence = self.decoder(snapshot)
            self.entries[key] = snapshot, evidence
            self.stats["fresh_video_decodes"] += 1
            self.stats["snapshot_bytes"] += len(snapshot)
        else:
            snapshot, evidence = self.entries[key]
            _prove_snapshot(path, snapshot)
            self.stats["video_byte_proofs"] += 1
        return evidence

    def prove(self, key, source, output):
        if key is None:
            _prove_files(source, output)
        else:
            snapshot, _ = self.entries[key]
            _prove_snapshot(source, snapshot)
            _prove_snapshot(output, snapshot)
        self.stats["payload_byte_proofs"] += 1


def _fatal_cuda(error, error_types):
    return isinstance(error, error_types) and error.status in (700, 702, 709, 710, 714, 715, 716, 717, 718, 719)


def _serve_requests(connection, decoder, error_types):
    evidence = _PackageEvidence(decoder)
    connection.send(("ready", None, evidence.stats))
    while message := connection.recv():
        operation, key, paths = message
        try:
            if operation == "begin":
                evidence.begin()
                result = None
            elif not evidence.active:
                raise ValueError("begin_package is required")
            elif operation == "end":
                evidence.end()
                result = None
            elif operation == "probe":
                result = evidence.probe(key, paths[0])
            else:
                assert operation == "prove"
                evidence.prove(key, *paths)
                result = None
        except Exception as error:
            detail = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
            if _fatal_cuda(error, error_types):
                connection.send(("fatal_cuda", (detail, error.status), evidence.stats))
                connection.close()
                return True
            connection.send(("error", detail, evidence.stats))
        else:
            connection.send(("ok", result, evidence.stats))
    evidence.end()
    connection.close()
    return False


def _serve(connection, device):
    import cupy as cp

    error_types = (cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError)
    try:
        cp.cuda.Device(device).use()
        context_anchor = cp.empty(1, dtype=cp.uint8)
    except Exception as error:
        detail = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"
        status = "fatal_cuda" if _fatal_cuda(error, error_types) else "worker_error"
        result = (detail, error.status) if status == "fatal_cuda" else detail
        connection.send((status, result, _statistics()))
        connection.close()
        if status == "fatal_cuda":
            os._exit(1)
        return

    def decode(snapshot):
        try:
            result = _decode_snapshot(snapshot, device)
        except Exception:
            cp.cuda.runtime.deviceSynchronize()
            raise
        cp.cuda.runtime.deviceSynchronize()
        return result

    if _serve_requests(connection, decode, error_types):
        os._exit(1)  # Do not run CUDA destructors in a poisoned context.
    del context_anchor


class VideoEvidence:
    """One persistent hardware validator; observations never trigger auto-restart."""

    def __init__(self, device=0):
        self.closed = False
        self.active = False
        self.stats = _statistics()
        self._paths, self._roots, self._video_ids = {}, set(), None
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, device), daemon=True)
        self.process.start()
        child.close()
        try:
            status, _ = self._receive()
            assert status == "ready"
        except VideoWorkerError:
            self.close()
            raise

    def __enter__(self):
        if self.closed:
            raise VideoWorkerError("video evidence worker is closed")
        return self

    def __exit__(self, exception_type, exception, tb):
        self.close()

    def _receive(self):
        try:
            status, result, self.stats = self.connection.recv()
        except (EOFError, OSError) as error:
            raise VideoWorkerError(f"video validator exited: pid={self.process.pid}, "
                                   f"alive={self.process.is_alive()}, exitcode={self.process.exitcode}") from error
        if status == "fatal_cuda":
            raise FatalVideoCudaError(*result)
        if status == "worker_error":
            raise VideoWorkerError(result)
        if status == "error":
            raise ValueError(result)
        return status, result

    def _request(self, operation, key=None, paths=()):
        if self.closed or not self.process.is_alive():
            raise VideoWorkerError("video validator is not running; the owning worker must exit")
        try:
            self.connection.send((operation, key, paths))
        except (BrokenPipeError, EOFError) as error:
            raise VideoWorkerError("video validator pipe closed; the owning worker must exit") from error
        status, result = self._receive()
        assert status == "ok"
        return result

    def begin_package(self):
        if self.active:
            raise ValueError("end the current video evidence package first")
        self._request("begin")
        self._paths.clear()
        self._roots.clear()
        self._video_ids = None
        self.active = True

    def end_package(self):
        if not self.active:
            raise ValueError("no active video evidence package")
        try:
            self._request("end")
        finally:
            self.active = False
            self._paths.clear()
            self._roots.clear()
            self._video_ids = None
        return dict(self.stats)

    def register_package(self, root):
        import pyarrow.parquet as pq

        if not self.active:
            raise ValueError("begin_package is required")
        root = Path(root).resolve()
        if root in self._roots:
            return
        rows = pq.read_table(root / "meta/files.parquet",
                             columns=["file_id", "relative_path", "storage_type"]).to_pylist()
        videos = [row for row in rows if row["storage_type"] == "video"]
        ids = {row["file_id"] for row in videos}
        if self._video_ids is None:
            self._video_ids = ids
        elif not ids.issubset(self._video_ids):
            raise ValueError("a later package introduced an unregistered video File ID")
        for row in videos:
            path = (root / row["relative_path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("registered video path escapes its package")
            if path in self._paths and self._paths[path] != row["file_id"]:
                raise ValueError("one path cannot bind to different video File IDs")
            self._paths[path] = row["file_id"]
        self._roots.add(root)

    def _key(self, path):
        if not self.active:
            raise ValueError("begin_package is required")
        if path not in self._paths:
            found = False
            for root in path.parents:
                if (root / "dataset.json").is_file() and (root / "meta/files.parquet").is_file():
                    self.register_package(root)
                    found = True
                    break
            if not found:
                raise ValueError(f"payload is outside a registered WMData package: {path}")
        return self._paths[path] if path in self._paths else None

    def probe(self, path):
        path = Path(path).resolve()
        key = self._key(path)
        if key is None:
            raise ValueError(f"video is absent from the registered package: {path}")
        return self._request("probe", key, (str(path),))

    def input_probe(self, root):
        root = Path(root).resolve()

        def callback(path):
            path = Path(path).resolve()
            if path.is_relative_to(root):
                self.register_package(root)
            return self.probe(path)

        return callback

    output_probe = input_probe

    def prove_payload(self, source, output):
        source, output = Path(source).resolve(), Path(output).resolve()
        key = self._key(source)
        if key is not None and self._key(output) != key:
            raise ValueError("source and output do not reference the same registered video File ID")
        self._request("prove", key, (str(source), str(output)))

    def close(self):
        if self.closed:
            return
        try:
            if not self.connection.closed and self.process.is_alive():
                try:
                    self.connection.send(None)
                except BrokenPipeError:
                    pass  # A reported fatal error may already have closed the child pipe.
                self.process.join(timeout=2)
        finally:
            if self.process.is_alive():
                self.process.kill()
            self.process.join()
            self.connection.close()
            self.closed = True
            self.active = False
            self._paths.clear()
            self._roots.clear()
            self._video_ids = None
            self.stats["released_snapshot_bytes"] += self.stats["snapshot_bytes"]
            self.stats["snapshot_bytes"] = 0
