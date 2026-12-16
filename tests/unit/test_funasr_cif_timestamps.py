"""Replay the SEACO CIF trace from https://github.com/modelscope/FunASR/issues/3934.

The upstream fix is https://github.com/modelscope/FunASR/pull/3935.
The local patch was retired on 2026-12-06 with the FunASR 1.4.29 upgrade.
"""

import torch
from funasr.models.seaco_paraformer import model as seaco_model
from funasr.utils.postprocess_utils import sentence_postprocess
from funasr.utils.timestamp_tools import ts_prediction_lfr6_standard

import src.core.funasr_engine  # noqa: F401  # Verify the binding after engine import.


def test_single_frame_double_fire_keeps_token_with_segment_timestamp() -> None:
    alphas = torch.tensor([0.0335148, 0.0, 0.0, 0.0, 0.2435439, 1.7229414])
    peaks = torch.tensor([0.0335148, 0.0335148, 0.0335148, 0.0335148, 0.2770587, 2.0])

    _, timestamps = ts_prediction_lfr6_standard(alphas, peaks, ["嗯"], vad_offset=0)

    assert len(timestamps) == 1
    start, end = timestamps[0]
    assert 0 <= start < end <= 120
    sentence_postprocess(["嗯"], timestamps)
    assert seaco_model.ts_prediction_lfr6_standard is ts_prediction_lfr6_standard
