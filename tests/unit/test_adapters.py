import pytest

from src.adapters.text import join_transcript_texts, seconds_to_srt_time


@pytest.mark.parametrize(("seconds", "expected"), [
    (0, "00:00:00,000"),
    (-1, "00:00:00,000"),
    (1.234, "00:00:01,234"),
    (59.9996, "00:01:00,000"),
    (3661.234, "01:01:01,234"),
])
def test_seconds_to_srt_time(seconds: float, expected: str) -> None:
    assert seconds_to_srt_time(seconds) == expected


@pytest.mark.parametrize(("parts", "expected"), [
    (["你好", "世界"], "你好世界"),
    (["你好。", "世界"], "你好。世界"),
    (["你好,", "世界"], "你好,世界"),
    (["“你好”", "“世界”"], "“你好”“世界”"),
    (["用", "Python"], "用 Python"),
    (["Hello", "世界"], "Hello 世界"),
    (["Ａ", "世界"], "Ａ 世界"),
    (["用，", "“Python”"], "用，“Python”"),
    (["“Python”", "写"], "“Python” 写"),
    (["“Python”", "works"], "“Python” works"),
    (["2024", "年"], "2024 年"),
    (["２０２４", "年"], "２０２４ 年"),
    (["30。", "你呢"], "30。你呢"),
    (["30｡  ", "\tあなたは"], "30｡あなたは"),
    (["Python", "（写）"], "Python（写）"),
    (["「你好」", "Python"], "「你好」Python"),
    (["你好…", "Python"], "你好… Python"),
    (["你好—", "Python"], "你好— Python"),
    (["Hello", "world"], "Hello world"),
    (["ハロー", "せかい"], "ハローせかい"),
    (["ハロー", "ｶﾅ"], "ハローｶﾅ"),
    (["ｶﾞ", "かな"], "ｶﾞかな"),
    (["안녕하세요", "여러분"], "안녕하세요 여러분"),
    (["（…）", "世界"], "（…）世界"),
    (["你好", "🌏", "世界"], "你好 🌏 世界"),
    (["你好", "𠀀"], "你好𠀀"),
    (["﨑", "山"], "﨑山"),
    (["人々", "〇"], "人々〇"),
    (["人々", "Python"], "人々 Python"),
    (["〇", "Python"], "〇 Python"),
    (["你好", "世界 Hello", "朋友", "再见"], "你好世界 Hello 朋友再见"),
    (["  你好\t", "\n世界  "], "你好世界"),
    (["", "你好", " \t ", "世界", ""], "你好世界"),
    (["", " \t "], ""),
    (["  Hello world  "], "Hello world"),
    ([], ""),
])
def test_join_transcript_texts(parts: list[str], expected: str) -> None:
    assert join_transcript_texts(parts) == expected
