from pathlib import Path

import pytest

from core.captions import CaptionError, parse_vtt

EXCERPT = Path(__file__).resolve().parents[1] / "fixtures" / "youtube" / "s2maZNnHEvg.zh-TW.excerpt.vtt"


def vtt(*cues, header="WEBVTT\nKind: captions\nLanguage: zh-TW"):
    body = "\n\n".join(f"{timing}\n{text}" for timing, text in cues)
    return f"{header}\n\n{body}\n"


# ---------------------------------------------------------------- a real YouTube file
def test_real_excerpt_parses_into_timed_segments():
    segments = parse_vtt(EXCERPT.read_text(encoding="utf-8"))
    assert len(segments) == 20
    first = segments[0]
    assert (first.start, first.end, first.text) == (22.0, 22.366, "投資朋友")
    assert segments[1].text == "歡迎收聽早晨財經速解讀"
    assert segments[3].text == "2026年11月27號禮拜五早上8:31"  # digits and a colon inside the text survive


def test_real_excerpt_segments_are_in_order_and_non_overlapping_in_start_times():
    segments = parse_vtt(EXCERPT.read_text(encoding="utf-8"))
    starts = [segment.start for segment in segments]
    assert starts == sorted(starts)
    assert all(segment.end >= segment.start for segment in segments)


# ---------------------------------------------------------------- timestamps
@pytest.mark.parametrize(
    "timing, start, end",
    [
        ("00:00:01.500 --> 00:00:02.250", 1.5, 2.25),
        ("01:02:03.000 --> 01:02:04.000", 3723.0, 3724.0),  # hours
        ("02:03.500 --> 02:05.000", 123.5, 125.0),  # minutes only
        ("00:00:01,500 --> 00:00:02,000", 1.5, 2.0),  # SRT-style comma
        ("00:00:01.000 --> 00:00:02.000 align:start position:0%", 1.0, 2.0),  # cue settings
    ],
)
def test_timestamp_formats(timing, start, end):
    (segment,) = parse_vtt(vtt((timing, "字幕")))
    assert (segment.start, segment.end) == (start, end)


def test_end_before_start_is_clamped_to_the_start():
    (segment,) = parse_vtt(vtt(("00:00:05.000 --> 00:00:04.000", "字幕")))
    assert segment.end == segment.start == 5.0


@pytest.mark.parametrize("timing", ["abc --> 00:00:02.000", "00:00:01.000 --> x:y", "1 --> 2"])
def test_unreadable_timing_is_an_error(timing):
    with pytest.raises(CaptionError):
        parse_vtt(vtt((timing, "字幕")))


# ---------------------------------------------------------------- text cleaning
def test_inline_tags_are_removed():
    (segment,) = parse_vtt(vtt(("00:00:01.000 --> 00:00:02.000", "<c.colorE5E5E5>台積電</c><00:00:01.500><c> 法說</c>")))
    assert segment.text == "台積電 法說"


def test_html_entities_are_unescaped():
    (segment,) = parse_vtt(vtt(("00:00:01.000 --> 00:00:02.000", "漲幅 &gt; 3% &amp; 量增")))
    assert segment.text == "漲幅 > 3% & 量增"


def test_multi_line_cue_is_joined_with_a_space():
    (segment,) = parse_vtt(vtt(("00:00:01.000 --> 00:00:03.000", "第一行\n第二行")))
    assert segment.text == "第一行 第二行"


def test_rolling_auto_captions_do_not_repeat_the_previous_line():
    text = vtt(
        ("00:00:01.000 --> 00:00:02.000", "今天聊台積電"),
        ("00:00:02.000 --> 00:00:03.000", "今天聊台積電\n外資買超"),
        ("00:00:03.000 --> 00:00:04.000", "外資買超\n投信也買"),
    )
    assert [s.text for s in parse_vtt(text)] == ["今天聊台積電", "外資買超", "投信也買"]


def test_identical_consecutive_cues_are_collapsed():
    text = vtt(("00:00:01.000 --> 00:00:02.000", "重複"), ("00:00:02.000 --> 00:00:03.000", "重複"))
    assert [s.text for s in parse_vtt(text)] == ["重複"]


def test_a_line_that_repeats_later_is_kept():
    text = vtt(
        ("00:00:01.000 --> 00:00:02.000", "好"),
        ("00:00:02.000 --> 00:00:03.000", "不好"),
        ("00:00:03.000 --> 00:00:04.000", "好"),
    )
    assert [s.text for s in parse_vtt(text)] == ["好", "不好", "好"]


def test_empty_cues_are_skipped():
    text = vtt(("00:00:01.000 --> 00:00:02.000", "   "), ("00:00:02.000 --> 00:00:03.000", "<c></c>"), ("00:00:03.000 --> 00:00:04.000", "有字"))
    assert [s.text for s in parse_vtt(text)] == ["有字"]


# ---------------------------------------------------------------- file layout
def test_header_note_and_style_blocks_are_ignored():
    text = (
        "WEBVTT\n\nNOTE 這是註解\n\nSTYLE\n::cue { color: white }\n\n"
        "cue-1\n00:00:01.000 --> 00:00:02.000\n字幕\n"
    )
    assert [s.text for s in parse_vtt(text)] == ["字幕"]  # a cue identifier line before the timing is fine


def test_windows_line_endings_and_a_byte_order_mark():
    text = "﻿WEBVTT\r\n\r\n00:00:01.000 --> 00:00:02.000\r\n字幕\r\n"
    assert [s.text for s in parse_vtt(text)] == ["字幕"]


@pytest.mark.parametrize("text", ["", "WEBVTT\n", "WEBVTT\n\nNOTE nothing here\n"])
def test_a_file_without_cues_has_no_segments(text):
    assert parse_vtt(text) == []
