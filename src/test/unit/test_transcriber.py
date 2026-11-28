from types import SimpleNamespace

import pytest

from core.transcriber import INITIAL_PROMPT, LANGUAGE, TranscribeError, Transcriber
from models.transcript_data import Transcript, TranscriptSegment, format_timestamp


def raw(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


class FakeModel:
    def __init__(self, segments, language="zh", duration=60.0):
        self.segments = segments
        self.info = SimpleNamespace(language=language, duration=duration)
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return iter(self.segments), self.info


class Factory:
    def __init__(self, model):
        self.model = model
        self.names = []

    def __call__(self, name):
        self.names.append(name)
        return self.model


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "abc123.m4a"
    path.write_bytes(b"audio")
    return path


def make(segments, model_name="medium", **model_kwargs):
    model = FakeModel(segments, **model_kwargs)
    factory = Factory(model)
    return Transcriber(model_name, model_factory=factory), model, factory


# --- transcribing -----------------------------------------------------------


def test_transcribes_segments_with_timestamps(audio, tmp_path):
    transcriber, _, _ = make([raw(0.0, 2.5, " 大家好 "), raw(2.5, 6.0, "今天聊台股")])
    result = transcriber.transcribe(audio, tmp_path / "transcripts")
    assert result.audio_name == "abc123.m4a"
    assert result.model == "medium"
    assert result.language == "zh"
    assert [(s.start, s.end, s.text) for s in result.segments] == [
        (0.0, 2.5, "大家好"),
        (2.5, 6.0, "今天聊台股"),
    ]


def test_blank_segments_are_dropped(audio, tmp_path):
    transcriber, _, _ = make([raw(0, 1, "  "), raw(1, 2, "有內容")])
    result = transcriber.transcribe(audio, tmp_path / "t")
    assert [s.text for s in result.segments] == ["有內容"]


def test_passes_chinese_settings_to_whisper(audio, tmp_path):
    transcriber, model, _ = make([raw(0, 1, "好")])
    transcriber.transcribe(audio, tmp_path / "t")
    path, kwargs = model.calls[0]
    assert path == str(audio)
    assert kwargs["language"] == LANGUAGE == "zh"
    assert kwargs["initial_prompt"] == INITIAL_PROMPT
    assert kwargs["vad_filter"] is True
    assert kwargs["condition_on_previous_text"] is False


def test_model_is_created_once_with_configured_name(audio, tmp_path):
    transcriber, _, factory = make([raw(0, 1, "好")], model_name="small")
    transcriber.transcribe(audio, tmp_path / "a")
    (tmp_path / "other.m4a").write_bytes(b"x")
    transcriber.transcribe(tmp_path / "other.m4a", tmp_path / "a")
    assert factory.names == ["small"]


def test_progress_callback_reports_position_and_total(audio, tmp_path):
    transcriber, _, _ = make([raw(0, 10, "一"), raw(10, 30, "二")], duration=60.0)
    seen = []
    transcriber.transcribe(audio, tmp_path / "t", on_progress=lambda done, total: seen.append((done, total)))
    assert seen == [(10, 60.0), (30, 60.0)]


def test_missing_audio_raises(tmp_path):
    transcriber, _, factory = make([raw(0, 1, "好")])
    with pytest.raises(TranscribeError, match="not found"):
        transcriber.transcribe(tmp_path / "missing.m4a", tmp_path / "t")
    assert factory.names == []


def test_silent_audio_raises_and_is_not_cached(audio, tmp_path):
    transcriber, _, _ = make([])
    with pytest.raises(TranscribeError, match="No speech"):
        transcriber.transcribe(audio, tmp_path / "t")
    assert not (tmp_path / "t" / "abc123.json").exists()


def test_model_failure_is_wrapped(audio, tmp_path):
    class Broken:
        def transcribe(self, *args, **kwargs):
            raise RuntimeError("out of memory")

    transcriber = Transcriber("medium", model_factory=lambda name: Broken())
    with pytest.raises(TranscribeError, match="out of memory"):
        transcriber.transcribe(audio, tmp_path / "t")


def test_failure_in_the_middle_leaves_no_cache(audio, tmp_path):
    def segments():
        yield raw(0, 1, "前半段")
        raise RuntimeError("decode error")

    class Model:
        def transcribe(self, *args, **kwargs):
            return segments(), SimpleNamespace(language="zh", duration=60.0)

    transcriber = Transcriber("medium", model_factory=lambda name: Model())
    with pytest.raises(TranscribeError, match="decode error"):
        transcriber.transcribe(audio, tmp_path / "t")
    assert not (tmp_path / "t" / "abc123.json").exists()


# --- cache ------------------------------------------------------------------


def test_second_call_uses_cache_without_loading_model(audio, tmp_path):
    transcripts = tmp_path / "t"
    first, _, _ = make([raw(0, 2, "第一次")])
    expected = first.transcribe(audio, transcripts)

    second, model, factory = make([raw(0, 2, "不該被用到")])
    result = second.transcribe(audio, transcripts)
    assert result == expected
    assert factory.names == []
    assert model.calls == []


def test_cache_is_valid_json_on_disk_with_no_temp_file_left(audio, tmp_path):
    transcripts = tmp_path / "t"
    transcriber, _, _ = make([raw(0, 2, "內容")])
    transcriber.transcribe(audio, transcripts)
    files = sorted(p.name for p in transcripts.iterdir())
    assert files == ["abc123.json"]
    assert Transcript.model_validate_json((transcripts / "abc123.json").read_text(encoding="utf-8"))


def test_different_model_ignores_cache(audio, tmp_path):
    transcripts = tmp_path / "t"
    make([raw(0, 2, "舊")], model_name="small")[0].transcribe(audio, transcripts)
    transcriber, model, _ = make([raw(0, 2, "新")], model_name="medium")
    result = transcriber.transcribe(audio, transcripts)
    assert result.model == "medium"
    assert result.segments[0].text == "新"
    assert len(model.calls) == 1


def test_corrupt_cache_is_replaced(audio, tmp_path):
    transcripts = tmp_path / "t"
    transcripts.mkdir()
    (transcripts / "abc123.json").write_text("{broken", encoding="utf-8")
    transcriber, _, _ = make([raw(0, 2, "重新轉")])
    result = transcriber.transcribe(audio, transcripts)
    assert result.segments[0].text == "重新轉"
    assert Transcript.model_validate_json((transcripts / "abc123.json").read_text(encoding="utf-8")) == result


def test_chinese_text_is_stored_readably(audio, tmp_path):
    transcripts = tmp_path / "t"
    make([raw(0, 2, "台積電")])[0].transcribe(audio, transcripts)
    assert "台積電" in (transcripts / "abc123.json").read_text(encoding="utf-8")


# --- transcript helpers -----------------------------------------------------


def sample_transcript():
    return Transcript(
        audio_name="a.m4a",
        model="medium",
        language="zh",
        duration_seconds=4000,
        segments=[
            TranscriptSegment(start=0, end=5, text="開場"),
            TranscriptSegment(start=3725, end=3730, text="結尾"),
        ],
    )


def test_to_text_plain():
    assert sample_transcript().to_text() == "開場\n結尾"


def test_to_text_with_timestamps():
    assert sample_transcript().to_text(with_timestamps=True) == "[00:00] 開場\n[1:02:05] 結尾"


@pytest.mark.parametrize(
    "seconds, expected",
    [(0, "00:00"), (59.9, "00:59"), (61, "01:01"), (3599, "59:59"), (3600, "1:00:00")],
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected
