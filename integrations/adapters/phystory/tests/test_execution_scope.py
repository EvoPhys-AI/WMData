"""Check pipelined patch ordering, Target-only dispatch, and lifetime restoration."""
from types import ModuleType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from wmtrain.execution.scope import optimized_runtime


class RuntimeScopeTest(unittest.TestCase):
    def test_lifetime(self):
        for fail in (False, True):
            events = []

            class Scope:
                def __init__(self, name):
                    self.name = name

                def __enter__(self):
                    events.append('enter_' + self.name)
                    return self

                def __exit__(self, *error):
                    events.append('exit_' + self.name)

            class Ring(Scope):
                def __init__(self, fusion, directory):
                    super().__init__('ring')
                    self.consumed = 3
                    self.cache_views = 4

            def encode(batch, device):
                events.append('encode_' + str(batch.shape[2]))
                return batch

            def statistics():
                return {'calls': 7}

            backend = SimpleNamespace(fusion=SimpleNamespace(encode=encode),
                                      statistics=statistics, encoder=object())
            encoder = SimpleNamespace(backend=backend, config={'build_directory': '/tmp/test-build'},
                                      _load=lambda: events.append('load'))
            definitions = {
                'wmtrain.execution.async_shards': ('asynchronous_shards', lambda: Scope('shards')),
                'wmtrain.execution.parallel_frames': ('ParallelFrames', lambda module, workers: Scope('frames')),
                'wmtrain.execution.pinned_target': ('PinnedTarget', lambda backend: Scope('pinned')),
                'wmtrain.execution.ring.ring_patch': ('RingPatch', Ring),
            }
            modules = {}
            for name, (attribute, value) in definitions.items():
                module = ModuleType(name)
                setattr(module, attribute, value)
                modules[name] = module

            def run():
                with optimized_runtime(encoder) as active:
                    self.assertIs(active, encoder)
                    for frames in (1, 33):
                        batch = SimpleNamespace(shape=(2, 3, frames))
                        self.assertIs(backend.fusion.encode(batch, 'device'), batch)
                    self.assertEqual(backend.statistics(), {
                        'calls': 7, 'prefix_buffer_calls': 3, 'prefix_buffer_cache_views': 4})
                    if fail:
                        raise ValueError('test failure')

            with patch.dict(sys.modules, modules):
                if fail:
                    with self.assertRaisesRegex(ValueError, 'test failure'):
                        run()
                else:
                    run()
            self.assertIs(backend.fusion.encode, encode)
            self.assertIs(backend.statistics, statistics)
            self.assertEqual(events, ['load', 'enter_shards', 'enter_frames', 'enter_pinned',
                'encode_1', 'enter_ring', 'encode_33', 'exit_ring',
                'exit_pinned', 'exit_frames', 'exit_shards'])


if __name__ == '__main__':
    unittest.main()
