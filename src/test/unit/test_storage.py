from datetime import date, datetime, timedelta, timezone
from itertools import count

import pytest

from models.stock_card_data import StockCard
from models.video_data import ChannelMode, VideoInfo
from services.storage import STEPS, Storage, StorageError


@pytest.fixture
def clock():
    """A clock that moves one minute forward on every call, so created_at is strictly increasing."""
    ticks = count()
    start = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    return lambda: start + timedelta(minutes=next(ticks))


@pytest.fixture
def storage(clock):
    store = Storage(":memory:", clock=clock)
    yield store
    store.close()


def make_info(video_id="vid1", channel="股癌 Gooaye", upload_date=date(2026, 11, 20), **overrides):
    fields = {
        "video_id": video_id,
        "title": f"EP {video_id}",
        "channel": channel,
        "upload_date": upload_date,
        "duration_seconds": 3600,
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }
    fields.update(overrides)
    return VideoInfo(**fields)


def make_card(name="台積電", ticker="2330", **overrides):
    data = {"mention": {"name": name, "ticker": ticker, "market": "tw_listed"}}
    data.update(overrides)
    return StockCard.model_validate(data)


def ready_card():
    return StockCard.model_validate(
        {
            "mention": {"name": "台積電", "ticker": "2330", "market": "tw_listed"},
            "status": "ready",
            "estimates": {
                "interest_debt": 4000.0,
                "cash": 1000.0,
                "wacc": 0.075,
                "scenario_opm": {"trough": 0.06, "mid": 0.09, "peak": 0.13},
            },
            "numbers": {
                "price": 1000.0,
                "market_cap": 25000.0,
                "enterprise_value": 24000.0,
                "nopat_annualized": 1200.0,
                "invested_capital": 6000.0,
                "wacc": 0.075,
                "roic": 0.2,
                "spread": 0.125,
                "scenario_roic": {"trough": 0.1, "mid": 0.15, "peak": 0.2},
                "uses_estimates": True,
                "estimated_fields": ["roic", "wacc", "spread"],
            },
            "judgment": {
                "economics": "ROIC 長期高於資金成本",
                "duration": "先進製程需求可望延續",
                "governance": "資本支出與股利政策穩定",
                "company_type": "long_term_compounder",
                "company_type_note": "看再投資空間與估值",
                "blind_spots": ["地緣風險"],
            },
        }
    )


# ---------------------------------------------------------------- episodes


def test_save_and_get_episode(storage):
    info = make_info()
    storage.save_episode(info)
    record = storage.get_episode("vid1")
    assert record.info == info
    assert record.channel_mode == ChannelMode.STOCK_ANALYSIS  # detected from the channel name
    assert record.headline is None
    assert record.transcript_path is None
    assert record.analysis_path is None


def test_episode_without_date_or_duration_roundtrips(storage):
    info = make_info(upload_date=None, duration_seconds=None)
    storage.save_episode(info)
    assert storage.get_episode("vid1").info == info


def test_explicit_channel_mode_overrides_detection(storage):
    storage.save_episode(make_info(channel="某個新頻道"), ChannelMode.SUMMARY_ONLY)
    assert storage.get_episode("vid1").channel_mode == ChannelMode.SUMMARY_ONLY


def test_unknown_episode_returns_none(storage):
    assert storage.get_episode("missing") is None


def test_resaving_updates_details_but_keeps_outputs(storage):
    storage.save_episode(make_info())
    storage.update_episode_outputs("vid1", "標題", "transcripts/vid1.json", "analysis/vid1.json")
    storage.save_episode(make_info(title="新標題"))
    record = storage.get_episode("vid1")
    assert record.info.title == "新標題"
    assert record.headline == "標題"
    assert record.transcript_path == "transcripts/vid1.json"
    assert len(storage.list_episodes()) == 1


def test_update_outputs_changes_only_given_values(storage):
    storage.save_episode(make_info())
    storage.update_episode_outputs("vid1", transcript_path="transcripts/vid1.json")
    assert storage.update_episode_outputs("vid1", headline="費半重挫") is True
    record = storage.get_episode("vid1")
    assert record.transcript_path == "transcripts/vid1.json"
    assert record.headline == "費半重挫"
    assert record.analysis_path is None


def test_update_outputs_of_unknown_episode_returns_false(storage):
    assert storage.update_episode_outputs("missing", headline="x") is False


def test_history_is_newest_upload_first_with_undated_last(storage):
    storage.save_episode(make_info("old", upload_date=date(2026, 11, 1)))
    storage.save_episode(make_info("undated", upload_date=None))
    storage.save_episode(make_info("new", upload_date=date(2026, 11, 25)))
    assert [r.info.video_id for r in storage.list_episodes()] == ["new", "old", "undated"]


def test_same_upload_date_orders_by_most_recently_saved(storage):
    storage.save_episode(make_info("first", upload_date=date(2026, 11, 20)))
    storage.save_episode(make_info("second", upload_date=date(2026, 11, 20)))
    assert [r.info.video_id for r in storage.list_episodes()] == ["second", "first"]


def test_history_can_be_filtered_by_channel_mode(storage):
    storage.save_episode(make_info("gooaye", channel="股癌"))
    storage.save_episode(make_info("horn", channel="財金號角"))
    storage.save_episode(make_info("other", channel="不認識的頻道"))
    summary = storage.list_episodes(ChannelMode.SUMMARY_ONLY)
    assert [r.info.video_id for r in summary] == ["horn"]
    assert len(storage.list_episodes(ChannelMode.UNKNOWN)) == 1
    assert len(storage.list_episodes()) == 3


# ---------------------------------------------------------------- jobs


def test_new_job_has_all_steps_pending(storage):
    storage.save_episode(make_info())
    job = storage.get_job(storage.create_job("vid1"))
    assert job.video_id == "vid1"
    assert job.status == "pending"
    assert list(job.steps) == list(STEPS)
    assert {step.state for step in job.steps.values()} == {"pending"}


def test_step_transitions_move_job_to_running_then_done(storage):
    storage.save_episode(make_info())
    job_id = storage.create_job("vid1")

    storage.update_step(job_id, "download", "running")
    assert storage.get_job(job_id).status == "running"

    for step in STEPS[:-1]:
        storage.update_step(job_id, step, "done")
    assert storage.get_job(job_id).status == "running"  # the last step is still pending

    storage.update_step(job_id, "slides", "skipped")
    job = storage.get_job(job_id)
    assert job.status == "done"
    assert job.steps["slides"].state == "skipped"


def test_failed_step_records_error_and_fails_the_job(storage):
    storage.save_episode(make_info())
    job_id = storage.create_job("vid1")
    storage.update_step(job_id, "download", "done")
    storage.update_step(job_id, "transcribe", "failed", error="Audio file not found")
    job = storage.get_job(job_id)
    assert job.status == "failed"
    assert job.steps["transcribe"].error == "Audio file not found"
    assert job.steps["download"].error is None


def test_retrying_a_failed_step_clears_the_error(storage):
    storage.save_episode(make_info())
    job_id = storage.create_job("vid1")
    storage.update_step(job_id, "transcribe", "failed", error="boom")
    storage.update_step(job_id, "transcribe", "running")
    job = storage.get_job(job_id)
    assert job.status == "running"
    assert job.steps["transcribe"].error is None


def test_unknown_job_returns_none(storage):
    assert storage.get_job(999) is None


def test_updating_unknown_job_raises(storage):
    with pytest.raises(StorageError, match="Unknown job"):
        storage.update_step(999, "download", "running")


def test_updating_unknown_step_raises(storage):
    storage.save_episode(make_info())
    job_id = storage.create_job("vid1")
    with pytest.raises(StorageError, match="Unknown step"):
        storage.update_step(job_id, "upload", "running")


def test_creating_job_for_unknown_episode_raises(storage):
    with pytest.raises(StorageError, match="Unknown episode"):
        storage.create_job("missing")


def test_latest_job_id_returns_the_newest_job(storage):
    storage.save_episode(make_info())
    assert storage.latest_job_id("vid1") is None
    storage.create_job("vid1")
    second = storage.create_job("vid1")
    assert storage.latest_job_id("vid1") == second


# ---------------------------------------------------------------- cards


def test_replace_cards_keeps_list_order(storage):
    storage.save_episode(make_info())
    cards = [make_card("台積電", "2330"), make_card("聯發科", "2454"), make_card("鴻海", "2317")]
    storage.replace_cards("vid1", cards)
    assert [c.mention.name for c in storage.list_cards("vid1")] == ["台積電", "聯發科", "鴻海"]


def test_replace_cards_removes_the_previous_set(storage):
    storage.save_episode(make_info())
    storage.replace_cards("vid1", [make_card("台積電"), make_card("聯發科", "2454")])
    storage.replace_cards("vid1", [make_card("鴻海", "2317")])
    assert [c.mention.name for c in storage.list_cards("vid1")] == ["鴻海"]


def test_cards_are_kept_per_episode(storage):
    storage.save_episode(make_info("a"))
    storage.save_episode(make_info("b"))
    storage.replace_cards("a", [make_card("台積電")])
    assert storage.list_cards("b") == []


def test_list_cards_of_unknown_episode_is_empty(storage):
    assert storage.list_cards("missing") == []


def test_replace_cards_for_unknown_episode_raises(storage):
    with pytest.raises(StorageError):
        storage.replace_cards("missing", [make_card()])


def test_upsert_card_inserts_then_replaces_in_place(storage):
    storage.save_episode(make_info())
    storage.replace_cards("vid1", [make_card("台積電"), make_card("聯發科", "2454")])
    storage.upsert_card("vid1", 0, ready_card())
    cards = storage.list_cards("vid1")
    assert [c.status for c in cards] == ["ready", "context_only"]
    assert len(cards) == 2


def test_ready_card_roundtrips_unchanged(storage):
    storage.save_episode(make_info())
    original = ready_card()
    storage.replace_cards("vid1", [original])
    assert storage.list_cards("vid1") == [original]


def test_update_card_status_changes_status_and_note(storage):
    storage.save_episode(make_info())
    storage.replace_cards("vid1", [make_card()])
    updated = storage.update_card_status("vid1", 0, "insufficient_data", "證交所連不上")
    assert updated.status == "insufficient_data"
    stored = storage.list_cards("vid1")[0]
    assert stored.status == "insufficient_data"
    assert stored.note == "證交所連不上"
    assert stored.mention.name == "台積電"


def test_update_status_keeps_numbers_and_judgment(storage):
    storage.save_episode(make_info())
    storage.replace_cards("vid1", [ready_card()])
    storage.update_card_status("vid1", 0, "pending")
    stored = storage.list_cards("vid1")[0]
    assert stored.status == "pending"
    assert stored.numbers is not None
    assert stored.judgment is not None


def test_update_status_of_unknown_card_returns_none(storage):
    storage.save_episode(make_info())
    assert storage.update_card_status("vid1", 5, "pending") is None


def test_cannot_mark_a_card_ready_without_numbers(storage):
    storage.save_episode(make_info())
    storage.replace_cards("vid1", [make_card()])
    with pytest.raises(StorageError, match="ready"):
        storage.update_card_status("vid1", 0, "ready")
    assert storage.list_cards("vid1")[0].status == "context_only"


# ---------------------------------------------------------------- persistence


def test_data_survives_reopening_the_database_file(tmp_path, clock):
    db_path = tmp_path / "podcast.db"
    first = Storage(db_path, clock=clock)
    first.save_episode(make_info())
    first.update_episode_outputs("vid1", headline="標題", analysis_path="analysis/vid1.json")
    job_id = first.create_job("vid1")
    first.update_step(job_id, "download", "done")
    first.replace_cards("vid1", [ready_card()])
    first.close()

    second = Storage(db_path, clock=clock)
    try:
        assert second.get_episode("vid1").headline == "標題"
        assert second.get_job(job_id).steps["download"].state == "done"
        assert second.list_cards("vid1") == [ready_card()]
    finally:
        second.close()


def test_output_paths_are_stored_as_posix_text(storage, tmp_path):
    storage.save_episode(make_info())
    storage.update_episode_outputs("vid1", transcript_path=tmp_path / "t.json")
    assert storage.get_episode("vid1").transcript_path == (tmp_path / "t.json").as_posix()
