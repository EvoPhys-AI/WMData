"""Single-label test producer for the generic publication protocol."""
from pathlib import Path

from wmdata_checks.catalog import CHECKS
from wmdata_operator_support import package

CONTRACT = CHECKS['image_static'].contract()
METHOD_ID = 'evophys/test_publication@v1'


def evaluate(reader, config):
    target = reader.streams_by_id['rgb-0']
    rows = [{'timestamp_ns': row['timestamp_ns'], 'image_static_candidate': 'unknown'}
            for row in package.rows_for(reader, target)]
    return [package.Result(target, rows)], []


def produce(source, output, version, work, config):
    return package.publish(source, output, version, work, config, CONTRACT,
                           METHOD_ID, Path(__file__), evaluate)
