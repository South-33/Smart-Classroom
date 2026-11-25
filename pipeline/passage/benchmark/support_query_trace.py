"""Offline-only execution trace of the actual P065 support query.

No duplicate eligibility implementation, no changed decision, and no truth
input. Run in a single replay thread, never in production or a parallel job.
"""
from collections import Counter
from contextlib import contextmanager
import hashlib
import inspect
import sys
from unittest.mock import patch

from pipeline.passage.scene_crossing import SceneCrossingRuntime


@contextmanager
def capture_support_queries():
    original = SceneCrossingRuntime._cross_camera_support_pair
    lines, first = inspect.getsourcelines(original)
    source = {first+i: line.strip() for i, line in enumerate(lines)}
    nested = [c for c in original.__code__.co_consts if inspect.iscode(c) and c.co_name == 'available_edges']
    if len(nested) != 1 or sys.gettrace() is not None:
        raise RuntimeError('support trace requires original query and no active debugger')
    available_code, = nested
    window_skip = [i for i, line in source.items() if line == 'continue' and 'lower_ms' in source.get(i-1, '')]
    if len(window_skip) != 1:
        raise RuntimeError('available-edge trace shape changed')
    records = []

    def observed(self, *, direction, evidence_timestamp_ms, confidence, now_ms):
        hits = Counter()
        inventories = []

        def trace_query(frame, event, arg):
            if event == 'line':
                hits[frame.f_lineno] += 1
            return trace_query

        def trace_available(frame, event, arg):
            if event == 'line' and frame.f_lineno == window_skip[0]:
                hits[frame.f_lineno] += 1
            if event == 'return':
                local = frame.f_locals
                if arg is not None:
                    outside = hits[window_skip[0]] - sum(r['outside_window'] for r in inventories)
                    total = len(local['edges'])
                    inventories.append(dict(total=total, lower_ms=local['lower_ms'], upper_ms=local['upper_ms'],
                                            outside_window=outside, exhausted_capacity=total-outside-len(arg),
                                            available=[list(e) for e in arg]))
            return trace_available

        def dispatch(frame, event, arg):
            if event == 'call':
                if frame.f_code is original.__code__:
                    return trace_query
                if frame.f_code is available_code:
                    return trace_available
            return None

        if sys.gettrace() is not None:
            raise RuntimeError('active trace would be overwritten')
        sys.settrace(dispatch)
        try:
            result = original(self, direction=direction, evidence_timestamp_ms=evidence_timestamp_ms,
                              confidence=confidence, now_ms=now_ms)
        finally:
            sys.settrace(None)
        if len(inventories) not in (0, 2, 3) or any(r['exhausted_capacity'] < 0 for r in inventories):
            raise RuntimeError('support-query inventory trace incomplete')
        for name, row in zip(('ordinary_source', 'destination', 'masked_source'), inventories):
            row['kind'] = name
        records.append(dict(direction=direction, evidence_timestamp_ms=evidence_timestamp_ms,
                            confidence=confidence, now_ms=now_ms, result=result,
                            inventories=inventories, line_hits=dict(sorted(hits.items()))))
        return result

    payload = dict(source_sha256=hashlib.sha256(''.join(lines).encode()).hexdigest(),
                   source_lines=source, queries=records)
    with patch.object(SceneCrossingRuntime, '_cross_camera_support_pair', observed):
        yield payload
