"""Score explicit local text models without inventing a speaker assignment."""

import io
import json
import sys
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from benchmarks.ami_reference_words import ReferenceWord
from examples import latency, meetings, subtitle_check
from examples.corpus import CORPUS, Meeting, Segment


@pytest.mark.parametrize("model", ["qwen3-asr", "cohere-transcribe-2b"])
@pytest.mark.parametrize("language", ["zh", "en"])
async def test_text_only_scores_and_offline_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, language: str
) -> None:
    monkeypatch.setenv("ASR_BENCH_ROOT", str(tmp_path))
    if language == "zh":
        name = "R8009_M8018"
        monkeypatch.setitem(CORPUS["alimeeting"][name], "characters", 4)
        meeting = Meeting(name, b"input", 4, [Segment(0, 3, "A", "你好再见")])
        text = "你好，可见！"
    else:
        ref = {"A": [ReferenceWord("um", 0, 0.2), ReferenceWord("hello", 0.5, 1)]}
        meeting = Meeting("ES2004b", b"input", 2345, ref)
        text = "Hello!"
    calls = []

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        for field in (model, language, "verbose_json"):
            assert f"\r\n{field}\r\n".encode() in request.content
        calls.append(request)
        return httpx.Response(200, json={"model": model, "text": text, "segments": []})

    @asynccontextmanager
    async def test_server(port: int):
        assert port == 50701
        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:50701", transport=httpx.MockTransport(serve)
        ) as client:
            yield client

    monkeypatch.setattr(meetings, "gateway", test_server)
    result = await meetings.measure([meeting], 50701, model=model)
    (run,) = tmp_path.iterdir()
    offline = meetings.read_saved(meeting, run)
    assert len(calls) == 1 and offline["model"] == model
    assert offline == {
        k: v for k, v in result[meeting.name].items() if k not in ("http_s", "http_rtf")
    }
    assert text not in (run / "summary.json").read_text()
    assert "speaker_count" not in offline and "der_0.25" not in offline
    if language == "zh":
        assert offline["reference_characters"] == 4 and offline["cer"] == 0.25
        assert "cpcer" not in offline
    else:
        assert offline["verbatim"] == {"reference_words": 2, "wer": 0.5}
        assert offline["no-fillers"] == {"reference_words": 1, "wer": 0.0}


@pytest.mark.parametrize(
    "model", ["paraformer", "moss-transcribe-diarize", "deepgram-nova-3-diarize"]
)
async def test_incompatible_batch_refused_before_any_upload(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(meetings, "gateway", lambda _: pytest.fail("contacted a server"))
    zh = Meeting("zh", b"input", 1, [Segment(0, 1, "A", "你好")])
    en = Meeting("en", b"input", 1, {"B": [ReferenceWord("hi", 0, 1)]})
    with pytest.raises(ValueError, match="Choose"):
        await meetings.measure([zh, en], 50701, model=model)


def test_wrong_alias_in_saved_response_is_rejected(tmp_path: Path) -> None:
    meeting = Meeting("unit", b"input", 2, {"B": [ReferenceWord("hi", 0, 1)]})
    record = {"input_sha256": meeting.sha256, "response": {"model": "other", "text": "hi"}}
    (tmp_path / "unit.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Choose"):
        meetings.read_saved(meeting, tmp_path)


def test_explicit_model_cannot_relabel_a_saved_run(monkeypatch: pytest.MonkeyPatch) -> None:
    args = ["meetings", "ami", ".", "--saved", ".", "--model", "qwen3-asr"]
    monkeypatch.setattr(sys, "argv", args)
    with patch.object(meetings, "load_meetings") as loader, pytest.raises(SystemExit) as exit_code:
        meetings.main()
    assert exit_code.value.code == 2
    loader.assert_not_called()


@pytest.mark.parametrize("language", ["zh", "en"])
def test_cohere_latency_uses_the_same_demo(language: str) -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(bytes(32000))
    with patch.object(latency, "synthesize", return_value=buffer.getvalue()) as synth:
        audio, duration = latency.sample_audio(language, "cohere-transcribe-2b", None)
    synth.assert_called_once_with(latency.SCRIPTS[language])
    assert audio == buffer.getvalue() and duration == 1


@pytest.mark.parametrize(("partial", "changed"), [(False, False), (True, False), (False, True)])
async def test_subtitles_can_omit_text_despite_successful_requests(
    partial: bool, changed: bool
) -> None:
    meeting = Meeting("synthetic", b"audio", 4, [Segment(0, 3, "A", "你好再见")])
    words = "你好" if partial else "你好再见"
    formats: list[str] = []

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/v1/models/current":
            return httpx.Response(200, json={"queue_size": 0})
        assert request.method == "POST" and request.url.path == "/v1/audio/transcriptions"
        for value in ("audio", "zh", "cohere-transcribe-2b"):
            assert f"\r\n{value}\r\n".encode() in request.content
        for fmt in ("srt", "vtt"):
            if f"\r\n{fmt}\r\n".encode() in request.content:
                formats.append(fmt)
                cue = f"1\n00:00:00,000 --> 00:00:02,000\n{words}！\n"
                if fmt == "vtt":
                    cue = "WEBVTT\n\n" + cue.replace(",", ".")
                return httpx.Response(200, text=cue)
        assert b"\r\nverbose_json\r\n" in request.content
        formats.append("verbose_json")
        segments = [
            {"text": "你好，", "words": [{"word": "你好"}]},
            {"text": "再见！", "words": [] if partial else [{"word": "再见"}]},
        ]
        text = "您好，再见！" if changed and len(formats) == 4 else "你好，再见！"
        return httpx.Response(
            200, json={"model": "cohere-transcribe-2b", "text": text, "segments": segments}
        )

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:50701", transport=httpx.MockTransport(serve)
    )
    with patch.object(httpx, "AsyncClient", return_value=client):
        result = await subtitle_check.check(meeting, 50701)
    assert formats == ["verbose_json", "srt", "vtt", "verbose_json"]
    assert result["normalized_characters"] == 4
    assert result["word_entries"] == (1 if partial else 2)
    assert result["text_segments_without_words"] == int(partial)
    assert result["repeat_matches"] is not changed
    assert result["review_required"] is (partial or changed)
    for fmt in ("srt", "vtt"):
        assert result[fmt] == {
            "cues": 1,
            "normalized_characters": len(words),
            "matches_text": not partial,
            "matches_words": True,
        }
    assert "你好" not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize(
    ("fmt", "body"),
    [
        ("vtt", "1\n00:00:00.000 --> 00:00:01.000\n你好"),
        ("srt", "1\n00:00:00,000 --> 00:00:01,000\n"),
        ("srt", "2\n00:00:00,000 --> 00:00:01,000\n你好"),
    ],
)
def test_reject_malformed_subtitle_check(fmt: str, body: str) -> None:
    with pytest.raises(ValueError, match="cue|WebVTT"):
        subtitle_check.cue_text(fmt, body)


def test_subtitle_check_does_not_count_markup_or_timestamps() -> None:
    vtt = "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n&lt;noise&gt;再见！"
    assert subtitle_check.cue_text("vtt", vtt) == (1, "再见")
    with pytest.raises(ValueError, match="Mandarin"):
        subtitle_check.transcript(json.dumps({"text": "[noise]", "segments": []}))


async def test_subtitle_check_rejects_non_vtt_response() -> None:
    def unexpected(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="1\n00:00:00,000 --> 00:00:01,000\n你好")

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:50701", transport=httpx.MockTransport(unexpected)
    ) as client:
        with pytest.raises(ValueError, match="VTT"):
            await subtitle_check.transcribe(client, b"audio", subtitle_check.MODEL, "zh", "vtt")
