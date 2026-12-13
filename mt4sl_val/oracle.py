"""Oracle (A7): compares the follow-up output with the source output of the same SUT.

N1 (isolated signs, top-k): the relation holds if the source top-1 stays top-1; the violation is weak if it drops to
top-2/3 and strong if it leaves the top-3. With fewer than 3 hypotheses (a SUT that only gives its answer) a changed
top-1 is just 'violated'. N2 and N3 come with the R&D system (sequences and sentences).
An MR is only effective if it violates above the noise measured by MR0 (compare rates in the report).
"""
from __future__ import annotations


def n1(source_topk, followup_topk):
    """'kept', 'weak', 'strong' or 'violated'. topk: [(gloss, score), ...] best first, as written by sut.predict."""
    label = source_topk[0][0]
    glosses = [g for g, _ in followup_topk]
    if glosses and glosses[0] == label:
        return 'kept'
    if len(glosses) < 3:
        return 'violated'  # no top-3 to grade the violation
    return 'weak' if label in glosses[:3] else 'strong'


COMPARATORS = {'N1': n1}  # chosen by InterfaceSpec.output_level
