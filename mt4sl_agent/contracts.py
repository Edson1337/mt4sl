"""Typed contracts of the agent harness: the SUT output and the interface spec written by the analyst (A1)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Output(BaseModel):
    """What an adapter returns for one input (as a dict; the harness validates it here).

    N1 (isolated signs): topk, best first. A SUT that only exposes its answer gives one entry with score 1.0; the
    oracle then cannot tell weak from strong violations. N2 (sequence) and N3 (sentence) come with the R&D system.
    """
    topk: list[tuple[str, float]] = Field(min_length=1)
    sequence: Optional[list[str]] = None
    sentence: Optional[str] = None
    sentence_selected: Optional[bool] = None

    @field_validator('topk')
    @classmethod
    def _probabilities(cls, v):
        s = [p for _, p in v]
        if any(not 0 <= p <= 1 for p in s) or sum(s) > 1 + 1e-6:
            raise ValueError('topk scores must be probabilities (softmax), each in [0, 1] and summing to <= 1')
        if any(a < b for a, b in zip(s, s[1:])):
            raise ValueError('topk must be sorted by decreasing score')
        return v


class SpecField(BaseModel):
    """One spec field: a value with its evidence, or `unknown` with what was searched and where."""
    value: Optional[str] = None
    evidence: list[str] = []          # "path:line" (or line range) the value came from
    unknown: bool = False
    justification: str = ''

    @model_validator(mode='after')
    def _known_or_justified(self):
        if self.unknown and not self.justification.strip():
            raise ValueError('an unknown field needs a justification: what was searched and where')
        if not self.unknown and not (self.value or '').strip():
            raise ValueError('a known field needs a value (or mark it unknown)')
        return self


class InterfaceSpec(BaseModel):
    """A1 output: how to feed the SUT and read its answer, with evidence for every field."""
    input_space: SpecField
    extractor: SpecField
    extractor_version: SpecField
    keypoint_layout: SpecField
    normalization: SpecField
    output_level: SpecField
    vocabulary_source: SpecField
    train_data_source: SpecField
    weights: SpecField
    environment: SpecField
    run_command: SpecField

    @field_validator('input_space')
    @classmethod
    def _space(cls, f):
        if not f.unknown and f.value not in ('keypoints', 'pixels'):
            raise ValueError("input_space must be 'keypoints' or 'pixels'")
        return f

    @field_validator('output_level')
    @classmethod
    def _level(cls, f):
        if not f.unknown and f.value not in ('N1', 'N2', 'N3'):
            raise ValueError("output_level must be 'N1', 'N2' or 'N3'")
        return f

    def gaps(self) -> dict[str, str]:
        """Unknown fields -> the agent's justification (each becomes a question to the human)."""
        return {k: f.justification for k, f in self if f.unknown}

    def required_functions(self) -> list[str]:
        f = ['predict_video', 'vocabulary', 'train_data']
        return f + ['predict_keypoints', 'normalize'] if self.input_space.value == 'keypoints' else f


InputSpace = Literal['keypoints', 'pixels']
