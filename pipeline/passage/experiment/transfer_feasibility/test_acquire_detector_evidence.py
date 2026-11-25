from types import SimpleNamespace

import pytest

from pipeline.passage.experiment.transfer_feasibility.acquire_detector_evidence import complement


def test_complement_requires_all_preselected_remaining_scenes():
    a,b,c = (('a','positive'),('b','retreat'),('c','negative'))
    scenes = [SimpleNamespace(key=k) for k in (a,b,c)]
    assert complement(scenes,{a},{b,c}) == tuple(scenes[1:])
    for previous, selected in [({a},{b}),({a},{a,b,c}),({a,('other','positive')},{b,c})]:
        with pytest.raises(ValueError,match='complement'):
            complement(scenes,previous,selected)
