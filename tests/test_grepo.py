import torch

from clues.grepo import _fix_inferer_positions, _parse_issue_info


def test_parse_issue_info_single_and_concatenated():
    one = '{"number": 65, "title": "slow", "body": "x"}'
    assert [i["number"] for i in _parse_issue_info(one)] == [65]
    two = one + '\n{"number": 66, "title": "t", "body": ""}'
    assert [i["number"] for i in _parse_issue_info(two)] == [65, 66]
    assert _parse_issue_info("") == []


def test_inferer_positions_mapped_only_when_mostly_dead():
    alive = torch.tensor([False, False, True, False, True, True])  # alive ids: 2, 4, 5
    assert _fix_inferer_positions([0, 1], alive) == [2, 4]  # positions -> ids
    assert _fix_inferer_positions([4, 5], alive) == [4, 5]  # already ids
