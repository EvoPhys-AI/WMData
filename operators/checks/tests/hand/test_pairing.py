import pytest

from hand_fixtures import profile, policy
from wmdata_qc_review.common import LANDMARK_SCHEMA, WRIST_SCHEMA
from wmdata_checks.hand.wrist_consistency.pairing import select_pairs


def test_pairs_are_separated_by_source_side_and_trajectory():
    profiles = [profile(f'{side}-{source}-{schema}', schema, source, side)
                for side in ('left', 'right') for source in ('native', 'fitted')
                for schema in (LANDMARK_SCHEMA, WRIST_SCHEMA)]
    config = policy()
    config['hand']['enable_wrist_consistency'] = True
    pairs, unresolved = select_pairs(profiles, config)
    assert len(pairs) == 4 and not unresolved
    assert not select_pairs([profile(), profile('wrist', WRIST_SCHEMA, trajectory=1)], config)[0]


def test_ambiguous_or_different_sources_never_silently_pair():
    a, b = profile(), profile('wrist', WRIST_SCHEMA, 'other')
    config = policy()
    config['hand']['enable_wrist_consistency'] = True
    assert not select_pairs([a, b], config)[0]
    b['stream']['provenance_id'] = 'source'
    assert not select_pairs([a, b, profile('duplicate')], config)[0]


def test_explicit_pair_and_invalid_bindings():
    a, b = profile(), profile('wrist', WRIST_SCHEMA, 'wrist-method')
    config = policy()
    config['hand']['wrist_landmark_pairs'] = [{'landmark_stream_id': 'landmarks', 'wrist_stream_id': 'wrist'}]
    assert len(select_pairs([a, b], config)[0]) == 1
    b['stream']['side'] = 'right'
    with pytest.raises(ValueError, match='invalid'):
        select_pairs([a, b], config)
    with pytest.raises(ValueError, match='missing'):
        select_pairs([a], config)
