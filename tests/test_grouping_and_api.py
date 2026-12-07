"""Tests for lecture chunk planning, smart start, seek preemption, incremental cache, and API."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import yaml
from fastapi.testclient import TestClient

from sjtu_mpv_sub import pipeline as pipeline_mod
from sjtu_mpv_sub.config import AppConfig, load_config
from sjtu_mpv_sub.media import ResolvedSegment, detect_lecture_start_async
from sjtu_mpv_sub.models import AsrSentence, BilingualCue, PlayRequest, SegmentInput, StreamSource
from sjtu_mpv_sub.pipeline import (
    LecturePipeline,
    build_chunk_plan,
    build_chunk_task_for_global_span,
    format_ranges_summary,
    format_timestamp_mmss,
    is_pos_covered,
    make_session_key,
    merge_dedup_asr,
    merge_dedup_cues,
    merge_ranges,
    select_core_chunk_sentences,
    subtract_ranges,
)
from sjtu_mpv_sub.server import create_app, should_idle_exit
from sjtu_mpv_sub.translator import LLMTranslator


class FakeProc:
    def __init__(self) -> None:
        self.exited = False

    def poll(self):
        return 0 if self.exited else None


class FakeIpcBase:
    def __init__(self, _pipe: str = "") -> None:
        self.time_pos: float | None = 0.0
        self.seeks: list[float] = []
        self.hud_states: list[dict] = []
        self.osd_messages: list[str] = []
        self.user_cancel: bool = False
        self.reload_calls: int = 0

    def wait_ready(self, timeout: float = 10.0) -> bool:
        return True

    def reload_subtitles(self) -> bool:
        self.reload_calls += 1
        return True

    def show_osd(self, text: str, duration_ms: int = 3000) -> bool:
        self.osd_messages.append(text)
        return True

    def get_time_pos(self) -> float | None:
        return self.time_pos

    def seek_absolute(self, seconds: float) -> bool:
        self.seeks.append(seconds)
        self.time_pos = seconds
        return True

    def send_hud_state(self, payload: dict) -> bool:
        self.hud_states.append(payload)
        return True

    def clear_hud(self) -> bool:
        return True

    def consume_user_cancel_flag(self) -> bool:
        return self.user_cancel


async def _zero_start_detector(*_args, **_kwargs) -> float:
    return 0.0


def _patch_fake_pipeline_media(monkeypatch, *, duration_sec: float) -> None:
    async def fake_resolve(segment, preferred_view="ppt", referer="", ffprobe_path="ffprobe"):
        return ResolvedSegment(
            course_id=segment.course_id,
            title=segment.title,
            video_url=segment.streams[0].url,
            audio_url=segment.streams[0].url,
            separate_audio=False,
            duration_sec=duration_sec,
            ppt_slices=segment.ppt_slices,
        )

    async def fake_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "resolve_segment_tracks_async", fake_resolve)
    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", fake_extract)
    monkeypatch.setattr(
        pipeline_mod,
        "resolve_tool_paths",
        lambda _cfg: {"mpv": "mock-mpv.exe", "ffmpeg": "mock-ffmpeg", "ffprobe": "mock-ffprobe"},
    )


def _write_test_config(
    tmp_path: Path,
    *,
    max_concurrency: int = 1,
    urgent_burst_concurrency: int = 1,
) -> AppConfig:
    cfg = load_config(tmp_path)
    cfg.dashscope.api_key = "sk-test-key"
    cfg.pipeline.max_concurrency = max_concurrency
    cfg.pipeline.urgent_burst_concurrency = urgent_burst_concurrency
    cfg.pipeline.seek_poll_interval_seconds = 0.05
    cfg.pipeline.seek_debounce_seconds = 0.05
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return cfg


def test_chunk_plan_accumulates_period_offsets() -> None:
    resolved = [
        ResolvedSegment(
            course_id=1,
            title="P1",
            video_url="https://example.com/1.mp4",
            audio_url="https://example.com/1.mp4",
            separate_audio=False,
            duration_sec=500.0,
            ppt_slices=[],
        ),
        ResolvedSegment(
            course_id=2,
            title="P2",
            video_url="https://example.com/2.mp4",
            audio_url="https://example.com/2.mp4",
            separate_audio=False,
            duration_sec=300.0,
            ppt_slices=[],
        ),
    ]
    chunks = build_chunk_plan(resolved, first_chunk_seconds=180, chunk_seconds=420)
    assert len(chunks) == 3
    assert chunks[0].period_offset_ms == 0 and chunks[0].start_sec == 0.0 and chunks[0].duration_sec == 180.0
    assert chunks[1].period_offset_ms == 0 and chunks[1].start_sec == 180.0 and chunks[1].duration_sec == 320.0
    assert chunks[2].period_offset_ms == 500000 and chunks[2].start_sec == 0.0 and chunks[2].duration_sec == 300.0


def test_interval_helpers_and_segment_boundary_slicing() -> None:
    merged = merge_ranges([(1000, 3000), (3200, 5000), (8000, 9000)], gap_tolerance_ms=500)
    assert merged == [(1000, 5000), (8000, 9000)]

    uncovered = subtract_ranges([(0, 12000)], merged)
    assert uncovered == [(0, 1000), (5000, 8000), (9000, 12000)]

    assert is_pos_covered(2500, merged) is True
    assert is_pos_covered(6500, merged) is False
    assert format_timestamp_mmss(1460) == "24:20"
    assert format_timestamp_mmss(3665) == "1:01:05"
    assert format_ranges_summary([(1460_000, 2700_000)]) == "24:20–45:00"

    resolved = [
        ResolvedSegment(
            course_id=10,
            title="P1",
            video_url="v1",
            audio_url="a1",
            separate_audio=False,
            duration_sec=300.0,
            ppt_slices=[],
        ),
        ResolvedSegment(
            course_id=11,
            title="P2",
            video_url="v2",
            audio_url="a2",
            separate_audio=False,
            duration_sec=300.0,
            ppt_slices=[],
        ),
    ]
    offsets = [0, 300_000]
    task1 = build_chunk_task_for_global_span(250_000, 100_000, resolved, offsets, index=0)
    assert task1 is not None
    assert task1.segment_idx == 0
    assert task1.start_sec == 250.0
    assert task1.duration_sec == 50.0  # Clipped to segment 0 end, never crossing into segment 1!
    assert task1.global_end_ms == 300_000

    task2 = build_chunk_task_for_global_span(300_000, 100_000, resolved, offsets, index=1)
    assert task2 is not None
    assert task2.segment_idx == 1
    assert task2.period_offset_ms == 300_000
    assert task2.start_sec == 0.0
    assert task2.duration_sec == 100.0


async def test_detect_lecture_start_skips_leading_silence_and_noise_spikes() -> None:
    seg = ResolvedSegment(
        course_id=1,
        title="P1",
        video_url="u1",
        audio_url="a1",
        separate_audio=False,
        duration_sec=3600.0,
        ppt_slices=[],
    )

    # Lecture starts at 1470s (24:30), with a 1-second cough/noise spike at 360s.
    async def mock_probe(_url: str, start_sec: float, _dur: float) -> float | None:
        if 358.0 <= start_sec <= 362.0:
            return -20.0  # Isolated noise spike; +15s and +30s remain silent!
        if start_sec >= 1470.0:
            return -22.0
        return -60.0

    detected = await detect_lecture_start_async(
        [seg],
        max_scan_sec=2400.0,
        step_sec=120.0,
        silence_db=-38.0,
        lead_sec=10.0,
        probe_fn=mock_probe,
    )
    assert 1445.0 <= detected <= 1475.0

    # Active immediately at start -> returns 0.0.
    async def active_start_probe(_url: str, _start_sec: float, _dur: float) -> float | None:
        return -24.0

    assert await detect_lecture_start_async([seg], probe_fn=active_start_probe) == 0.0

    # All probes fail -> degrades safely to 0.0.
    async def broken_probe(_url: str, _start_sec: float, _dur: float) -> float | None:
        return None

    assert await detect_lecture_start_async([seg], probe_fn=broken_probe) == 0.0


def test_make_session_key_orders_chronologically() -> None:
    req = PlayRequest(
        tecl_id=99,
        course_name="Physics",
        segments=[
            SegmentInput(course_id=202, title="第2节", begin_time="2026-11-23 09:00:00", streams=[StreamSource(view_num=1, url="u2")]),
            SegmentInput(course_id=201, title="第1节", begin_time="2026-11-23 08:00:00", streams=[StreamSource(view_num=1, url="u1")]),
        ],
    )
    assert make_session_key(req) == "tecl_99_201_202"


def test_should_idle_exit_logic() -> None:
    assert should_idle_exit(active_jobs=0, alive_mpv_count=0, idle_seconds=305, idle_limit_seconds=300) is True
    assert should_idle_exit(active_jobs=1, alive_mpv_count=0, idle_seconds=400, idle_limit_seconds=300) is False
    assert should_idle_exit(active_jobs=0, alive_mpv_count=1, idle_seconds=400, idle_limit_seconds=300) is False
    assert should_idle_exit(active_jobs=0, alive_mpv_count=0, idle_seconds=120, idle_limit_seconds=300) is False


def test_api_courses_and_progressive_play_with_cache_hit(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=3, urgent_burst_concurrency=1)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=250.0)

    asr_calls = 0
    launch_calls: list[Path] = []
    launch_kwargs: list[dict] = []
    ipcs: list[FakeIpcBase] = []

    class FakeASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            nonlocal asr_calls
            asr_calls += 1
            return [AsrSentence(start_ms=10000, end_ms=12000, text=f"Chunk line {asr_calls}")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh=f"翻译:{s.text}") for s in sentences]

        async def close(self):
            return None

    def fake_launcher(**kwargs):
        launch_calls.append(kwargs["video_edl_path"])
        launch_kwargs.append(kwargs)
        return FakeProc()

    def make_ipc(pipe):
        inst = FakeIpcBase(pipe)
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: FakeASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=fake_launcher,
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        assert client.get("/health").json()["api_key_configured"] is True

        put_resp = client.put(
            "/api/courses/888",
            json={"name": "AI Systems", "preferred_view": "camera", "glossary": ["Transformer"]},
        )
        assert put_resp.status_code == 200
        assert put_resp.json()["preferred_view"] == "camera"
        assert client.get("/api/courses/888").json()["glossary"] == ["Transformer"]

        payload = {
            "tecl_id": 888,
            "course_name": "AI Systems",
            "segments": [
                {
                    "course_id": 5001,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5001.mp4?key=first"}],
                }
            ],
        }
        job1 = client.post("/api/play", json=payload).json()
        for _ in range(40):
            status = client.get(f"/api/jobs/{job1['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert status["cache_hit"] is False
        assert status["chunks_total"] == 2
        assert status["chunks_done"] == 2
        assert asr_calls == 2
        assert ipcs[0].reload_calls >= 1
        assert len(launch_calls) == 1

        # Second call with new signed URL hits subtitle cache and skips ASR while refreshing EDL.
        payload["segments"][0]["streams"][0]["url"] = "https://live.sjtu.edu.cn/5001.mp4?key=refreshed"
        job2 = client.post("/api/play", json=payload).json()
        for _ in range(40):
            status2 = client.get(f"/api/jobs/{job2['job_id']}").json()
            if status2["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status2["state"] == "completed"
        assert status2["cache_hit"] is True
        assert asr_calls == 2  # No extra ASR calls!
        assert len(launch_kwargs) == 2
        assert launch_kwargs[0]["subtitle_display_mode"] == "overlay_box"
        assert launch_kwargs[0]["dock_margin_ratio"] == 0.14
        assert launch_kwargs[1]["subtitle_display_mode"] == "overlay_box"
        assert launch_kwargs[1]["dock_margin_ratio"] == 0.14
        edl_text = (tmp_path / "data" / "cache" / "tecl_888_5001" / "session.edl").read_text(encoding="utf-8")
        assert "key=refreshed" in edl_text
        meta = json.loads((tmp_path / "data" / "cache" / "tecl_888_5001" / "meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] is True
        assert meta["covered_ranges_ms"] == [[0, 250000]]


def test_pipeline_handles_silent_chunk_zero_and_reloads_on_chunk_one(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=250.0)

    launch_calls: list[Path] = []
    ipcs: list[FakeIpcBase] = []

    class SilentChunkZeroASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            if audio_path.name == "chunk_000.mp3":
                return []
            return [AsrSentence(start_ms=10000, end_ms=12000, text="Lecture begins now.")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="课程开始了。") for s in sentences]

        async def close(self):
            return None

    def fake_launcher(**kwargs):
        launch_calls.append(kwargs["video_edl_path"])
        return FakeProc()

    def make_ipc(pipe):
        inst = FakeIpcBase(pipe)
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: SilentChunkZeroASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=fake_launcher,
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 889,
            "course_name": "Physics II",
            "segments": [
                {
                    "course_id": 5002,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 1, "url": "https://live.sjtu.edu.cn/5002.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(40):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert status["chunks_total"] == 2
        assert status["chunks_done"] == 2
        assert len(launch_calls) == 1
        assert ipcs[0].reload_calls == 1

        sub_text = (tmp_path / "data" / "cache" / "tecl_889_5002" / "bilingual.ass").read_text(encoding="utf-8-sig")
        assert "Lecture begins now." in sub_text
        assert "课程开始了。" in sub_text
        assert "双语字幕加载中" not in sub_text

        meta = json.loads((tmp_path / "data" / "cache" / "tecl_889_5002" / "meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] is True


def test_pipeline_stops_background_chunks_and_preserves_incremental_cache_on_mpv_exit(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=700.0)

    seen_spans: list[tuple[float, float]] = []
    procs: list[FakeProc] = []
    extract_calls: list[float] = []

    async def tracking_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        extract_calls.append(start_sec)
        seen_spans.append((start_sec, duration_sec))
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", tracking_extract)

    class SlowChunkASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            if audio_path.name == "chunk_000.mp3":
                return [AsrSentence(start_ms=0, end_ms=1000, text="Intro line")]
            if procs:
                procs[-1].exited = True
            await asyncio.sleep(5.0)
            return [AsrSentence(start_ms=0, end_ms=1000, text="Should be canceled")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="译文") for s in sentences]

        async def close(self):
            return None

    def fake_launcher(**_kwargs):
        proc = FakeProc()
        procs.append(proc)
        return proc

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: SlowChunkASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=fake_launcher,
            ipc_factory=FakeIpcBase,
            on_mpv_started=on_mpv_started,
            mpv_exit_poll_interval=0.02,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 890,
            "course_name": "Electromagnetism",
            "segments": [
                {
                    "course_id": 5003,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 1, "url": "https://live.sjtu.edu.cn/5003.mp4?key=first"}],
                }
            ],
        }
        job1 = client.post("/api/play", json=payload).json()
        for _ in range(80):
            status = client.get(f"/api/jobs/{job1['job_id']}").json()
            if status["state"] in ("completed", "canceled", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "canceled"
        assert len(seen_spans) == 2  # Chunk 0 (0-90s) finished, chunk 1 canceled, chunk 2 never started.
        meta_path = tmp_path / "data" / "cache" / "tecl_890_5003" / "meta.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["complete"] is False
        assert meta["covered_ranges_ms"] == [[0, 90000]]

        # Re-launching resumes from 90s (fetching with 8s left overlap at 82s) without re-transcribing 0-90s!
        extract_calls.clear()
        job2 = client.post("/api/play", json=payload).json()
        assert job2["job_id"] != job1["job_id"]
        for _ in range(80):
            status2 = client.get(f"/api/jobs/{job2['job_id']}").json()
            if status2["state"] in ("completed", "canceled", "failed"):
                break
            time.sleep(0.05)
        assert status2["state"] == "canceled"
        assert extract_calls[0] == 82.0  # Skipped cached 0-90s while keeping 8s overlap!


def test_pipeline_instant_launch_auto_seeks_and_preempts_on_manual_seek(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=1)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=5400.0)

    events: list[str] = []
    extracted_spans: list[tuple[float, float]] = []
    ipcs: list[FakeIpcBase] = []

    async def fake_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        events.append(f"extract:{start_sec:.1f}:{duration_sec:.1f}")
        extracted_spans.append((start_sec, duration_sec))
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", fake_extract)

    async def detect_24_20(*_args, **_kwargs) -> float:
        events.append("detect_done")
        return 1460.0

    class SeekSimASR:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            self.calls += 1
            if self.calls == 2:
                # Simulate user jumping ahead to 1:10:00 (4200s) while chunk 1 is running!
                ipcs[0].time_pos = 4200.0
                await asyncio.sleep(0.18)
            return [AsrSentence(start_ms=500, end_ms=2000, text=f"Line {self.calls}")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="译文") for s in sentences]

        async def close(self):
            return None

    def fake_launcher(**kwargs):
        events.append("mpv_launched")
        assert kwargs.get("script_path") is not None
        assert kwargs.get("subtitle_display_mode") == "dock"
        assert kwargs.get("dock_margin_ratio") == 0.14
        return FakeProc()

    def make_ipc(pipe):
        inst = FakeIpcBase(pipe)
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: SeekSimASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=fake_launcher,
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=detect_24_20,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 892,
            "course_name": "Advanced Calculus",
            "segments": [
                {
                    "course_id": 5005,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5005.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(120):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert status["lecture_start_sec"] == 1460.0
        assert events[0] == "mpv_launched"  # mpv opened BEFORE detect & ASR!
        assert ipcs[0].seeks == [1460.0]

        # First chunk starts at 1460.0s (24:20) with 90s core + 15s right overlap, never touching 0..1460s!
        assert extracted_spans[0] == (1460.0, 105.0)
        assert all(start >= 1460.0 for start, _dur in extracted_spans)
        # Urgent preemption carved a padded 90s micro-chunk around 4200s (4190s..4303s)!
        assert any(4188.0 <= start <= 4195.0 and dur == 113.0 for start, dur in extracted_spans)

        # HUD received detecting, transcribing, and completed phases.
        phases = [h["phase"] for h in ipcs[0].hud_states]
        assert "detecting" in phases
        assert "transcribing" in phases
        assert phases[-1] == "completed"

        meta = json.loads((tmp_path / "data" / "cache" / "tecl_892_5005" / "meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] is True
        assert meta["lecture_start_sec"] == 1460.0
        assert meta["covered_ranges_ms"] == [[1460000, 5400000]]


def test_pipeline_normal_playback_during_detect_does_not_cancel_auto_seek(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=3600.0)

    extracted_starts: list[float] = []
    ipcs: list[FakeIpcBase] = []

    async def tracking_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        extracted_starts.append(start_sec)
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", tracking_extract)

    class AdvancingIpc(FakeIpcBase):
        def __init__(self, pipe: str = "") -> None:
            super().__init__(pipe)
            self._reads = 0

        def get_time_pos(self) -> float | None:
            # Advance smoothly past 5s (0.0 -> 2.0 -> 4.0 -> 6.0 -> 8.0) during detection!
            if not self.seeks:
                val = min(10.0, self._reads * 2.0)
                self._reads += 1
                return val
            return self.time_pos

    async def slow_detector(*_args, **_kwargs) -> float:
        await asyncio.sleep(0.85)
        return 1580.0

    class FastASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            return [AsrSentence(start_ms=0, end_ms=1000, text="Lecture line")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="译文") for s in sentences]

        async def close(self):
            return None

    def make_ipc(pipe):
        inst = AdvancingIpc(pipe)
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: FastASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=slow_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 894,
            "course_name": "Linear Algebra",
            "segments": [
                {
                    "course_id": 5007,
                    "title": "第1节",
                    "begin_time": "2026-11-24 18:00:00",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5007.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(120):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert ipcs[0].seeks == [1580.0]
        assert status["lecture_start_sec"] == 1580.0
        assert extracted_starts[0] == 1580.0


def test_pipeline_genuine_manual_seek_during_detect_cancels_auto_seek(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=3600.0)

    extracted_starts: list[float] = []
    ipcs: list[FakeIpcBase] = []
    detector_canceled = False

    async def tracking_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        extracted_starts.append(start_sec)
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", tracking_extract)

    class JumpingIpc(FakeIpcBase):
        def __init__(self, pipe: str = "") -> None:
            super().__init__(pipe)
            self._reads = 0

        def get_time_pos(self) -> float | None:
            self._reads += 1
            if self._reads <= 2:
                return 0.5
            self.time_pos = 900.0
            return 900.0

    async def slow_detector(*_args, **_kwargs) -> float:
        nonlocal detector_canceled
        try:
            await asyncio.sleep(5.0)
            return 1580.0
        except asyncio.CancelledError:
            detector_canceled = True
            raise

    class FastASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            return [AsrSentence(start_ms=0, end_ms=1000, text="Manual jump line")]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="译文") for s in sentences]

        async def close(self):
            return None

    def make_ipc(pipe):
        inst = JumpingIpc(pipe)
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: FastASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=slow_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 895,
            "course_name": "Manual Seek Test",
            "segments": [
                {
                    "course_id": 5008,
                    "title": "第1节",
                    "begin_time": "2026-11-24 18:00:00",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5008.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(120):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert detector_canceled is True
        assert ipcs[0].seeks == []
        assert status["lecture_start_sec"] == 900.0
        assert extracted_starts[0] == 900.0


def test_pipeline_respects_watch_later_and_mpv_user_cancel(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=3600.0)

    detect_called = False
    extracted_starts: list[float] = []
    ipcs: list[FakeIpcBase] = []

    async def tracking_extract(audio_url, start_sec, duration_sec, output_audio, referer="", ffmpeg_path="ffmpeg", timeout=120.0, **_kwargs):
        extracted_starts.append(start_sec)
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3fake")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "extract_audio_chunk_async", tracking_extract)

    async def fail_if_called_detector(*_args, **_kwargs) -> float:
        nonlocal detect_called
        detect_called = True
        return 0.0

    class CancelTriggerASR:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return [AsrSentence(start_ms=0, end_ms=1000, text="Resumed line")]
            ipcs[0].user_cancel = True
            await asyncio.sleep(5.0)
            return []

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="续播字幕") for s in sentences]

        async def close(self):
            return None

    def make_ipc(pipe):
        inst = FakeIpcBase(pipe)
        inst.time_pos = 1800.0  # Simulate mpv watch_later resuming at 30:00!
        ipcs.append(inst)
        return inst

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: CancelTriggerASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=fail_if_called_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 893,
            "course_name": "Quantum Mechanics",
            "segments": [
                {
                    "course_id": 5006,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 1, "url": "https://live.sjtu.edu.cn/5006.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(80):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "canceled", "failed"):
                break
            time.sleep(0.05)

        assert detect_called is False
        assert ipcs[0].seeks == []
        assert extracted_starts[0] == 1800.0
        assert status["state"] == "canceled"
        assert ipcs[0].hud_states[-1]["phase"] == "canceled"

        meta = json.loads((tmp_path / "data" / "cache" / "tecl_893_5006" / "meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] is False
        assert meta["covered_ranges_ms"] == [[1800000, 1890000]]


def test_api_cancel_job_endpoint(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=250.0)

    asr_started = threading.Event()

    class BlockingASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            asr_started.set()
            await asyncio.sleep(10.0)
            return []

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return []

        async def close(self):
            return None

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: BlockingASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=FakeIpcBase,
            on_mpv_started=on_mpv_started,
            mpv_exit_poll_interval=0.02,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 891,
            "course_name": "Cancel Test",
            "segments": [
                {
                    "course_id": 5004,
                    "title": "第1节",
                    "begin_time": "2026-11-23 08:00:00",
                    "streams": [{"view_num": 1, "url": "https://live.sjtu.edu.cn/5004.mp4?key=first"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        assert asr_started.wait(timeout=3.0)

        cancel_resp = client.post(f"/api/jobs/{job['job_id']}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["state"] == "canceled"

        for _ in range(30):
            health = client.get("/health").json()
            if health["active_jobs"] == 0:
                break
            time.sleep(0.05)
        assert client.get("/health").json()["active_jobs"] == 0
        assert client.get(f"/api/jobs/{job['job_id']}").json()["state"] == "canceled"


def test_pipeline_sends_plain_ppt_ocr_to_asr_and_structured_context_to_translator(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=90.0)

    captured_asr: list[dict] = []
    captured_translator: list[dict] = []

    class CapturingASR:
        async def transcribe_chunk(self, audio_path, language_hints, **kwargs):
            captured_asr.append({"language_hints": language_hints, **kwargs})
            return [AsrSentence(start_ms=500, end_ms=2500, text="Now we compute the eigenvalues.")]

        async def close(self):
            return None

    class CapturingTranslator:
        async def refine_and_translate(self, sentences, **kwargs):
            captured_translator.append(kwargs)
            return [
                BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="现在我们来计算特征值。")
                for s in sentences
            ]

        async def close(self):
            return None

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: CapturingASR(),
            translator_factory=lambda _c: CapturingTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=FakeIpcBase,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 896,
            "course_name": "线性代数和微分方程A",
            "segments": [
                {
                    "course_id": 5009,
                    "title": "第1节",
                    "begin_time": "2026-11-26 16:00:00",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5009.mp4?key=first"}],
                    "ppt_slices": [
                        {
                            "seek_sec": 10.0,
                            "ocr_text": "Eigenvalue decomposition Ax = lambda x",
                            "keywords": ["Eigenvalue", "Matrix"],
                        }
                    ],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(40):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert len(captured_asr) == 1
        assert captured_asr[0]["hotwords"] == {"Eigenvalue": 4, "Matrix": 4}
        assert captured_asr[0]["context_messages"] == [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Eigenvalue decomposition Ax = lambda x"}],
            }
        ]

        assert len(captured_translator) == 1
        assert captured_translator[0]["course_name"] == "线性代数和微分方程A"
        ppt_ctx = captured_translator[0]["ppt_context"]
        assert "PPT Keywords: Eigenvalue, Matrix" in ppt_ctx
        assert "PPT OCR:\n[10s] Eigenvalue decomposition Ax = lambda x" in ppt_ctx


def test_padded_chunk_task_clamps_to_period_and_anchor_bounds() -> None:
    resolved = [
        ResolvedSegment(
            course_id=10,
            title="P1",
            video_url="v1",
            audio_url="a1",
            separate_audio=False,
            duration_sec=2000.0,
            ppt_slices=[],
        ),
        ResolvedSegment(
            course_id=11,
            title="P2",
            video_url="v2",
            audio_url="a2",
            separate_audio=False,
            duration_sec=1000.0,
            ppt_slices=[],
        ),
    ]
    offsets = [0, 2000_000]
    anchor_ms = 1460_000

    # At anchor_ms: left fetch clamps to anchor_ms, right fetch expands +15s.
    t0 = build_chunk_task_for_global_span(
        anchor_ms,
        90_000,
        resolved,
        offsets,
        index=0,
        overlap_before_ms=8000,
        overlap_after_ms=15000,
        min_fetch_ms=anchor_ms,
    )
    assert t0 is not None
    assert (t0.global_start_ms, t0.global_end_ms) == (1460_000, 1550_000)
    assert (t0.effective_fetch_global_start_ms, t0.effective_fetch_global_end_ms) == (1460_000, 1565_000)
    assert t0.effective_fetch_start_sec == 1460.0
    assert t0.effective_fetch_duration_sec == 105.0

    # At period end: left fetch expands -8s, right fetch clamps to period 0 end (2000s).
    t1 = build_chunk_task_for_global_span(
        1950_000,
        600_000,
        resolved,
        offsets,
        index=1,
        overlap_before_ms=8000,
        overlap_after_ms=15000,
        min_fetch_ms=anchor_ms,
    )
    assert t1 is not None
    assert (t1.global_start_ms, t1.global_end_ms) == (1950_000, 2000_000)
    assert (t1.effective_fetch_global_start_ms, t1.effective_fetch_global_end_ms) == (1942_000, 2000_000)

    # At period 1 start: left fetch clamps to period 1 start (2000s), right expands +15s.
    t2 = build_chunk_task_for_global_span(
        2000_000,
        600_000,
        resolved,
        offsets,
        index=2,
        overlap_before_ms=8000,
        overlap_after_ms=15000,
        min_fetch_ms=anchor_ms,
    )
    assert t2 is not None
    assert t2.segment_idx == 1
    assert (t2.effective_fetch_global_start_ms, t2.effective_fetch_global_end_ms) == (2000_000, 2615_000)


def test_seam_selection_and_dedup_handles_timestamp_jitter() -> None:
    chunk0_raw = [
        AsrSentence(start_ms=85_000, end_ms=88_500, text="Before the seam."),
        AsrSentence(start_ms=89_500, end_ms=91_300, text="So for M by M matrix we have M factorial terms."),
    ]
    sel0, ctx0 = select_core_chunk_sentences(
        chunk0_raw,
        0,
        90_000,
        has_left_overlap=False,
        has_right_overlap=True,
    )
    assert ctx0 == []
    assert [s.text for s in sel0] == [
        "Before the seam.",
        "So for M by M matrix we have M factorial terms.",
    ]

    # Chunk 1 sees left-overlap context + slightly jittered copy of the seam sentence.
    chunk1_raw = [
        AsrSentence(start_ms=83_000, end_ms=84_800, text="Earlier left context."),
        AsrSentence(start_ms=85_000, end_ms=88_500, text="Before the seam."),
        AsrSentence(start_ms=89_100, end_ms=90_900, text="So for m by m matrix, we have m factorial terms"),
        AsrSentence(start_ms=91_600, end_ms=94_500, text="Like you have this kind of thing."),
    ]
    sel1, ctx1 = select_core_chunk_sentences(
        chunk1_raw,
        90_000,
        250_000,
        has_left_overlap=True,
        has_right_overlap=False,
    )
    assert ctx1 == ["Earlier left context.", "Before the seam."]
    assert len(sel1) == 2

    merged_asr = merge_dedup_asr(sel0, sel1)
    assert [s.text for s in merged_asr] == [
        "Before the seam.",
        "So for M by M matrix we have M factorial terms.",
        "Like you have this kind of thing.",
    ]

    cues0 = [
        BilingualCue(start_ms=89_500, end_ms=91_300, en="So for M by M matrix we have M factorial terms.", zh="所以M阶矩阵有M!项。")
    ]
    cues1 = [
        BilingualCue(start_ms=89_100, end_ms=90_900, en="So for m by m matrix, we have m factorial terms.", zh="因此对于m×m矩阵，我们有m的阶乘项。"),
        BilingualCue(start_ms=91_600, end_ms=94_500, en="Like you have this kind of thing.", zh="就像这样。"),
    ]
    merged_cues = merge_dedup_cues(cues0, cues1)
    assert len(merged_cues) == 2

    # Truncated cue gets replaced when incoming copy is >1.35x longer.
    truncated = [BilingualCue(start_ms=10_000, end_ms=13_000, en="We have", zh="我们有")]
    fuller = [BilingualCue(start_ms=10_000, end_ms=13_500, en="We have the determinant formula.", zh="我们有这个行列式公式。")]
    upgraded = merge_dedup_cues(truncated, fuller)
    assert len(upgraded) == 1
    assert upgraded[0].en == "We have the determinant formula."


def test_pipeline_speech_gap_recovery_retries_local_slice_and_respects_cap(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=60.0)

    slice_calls: list[tuple[float, float]] = []
    seen_max_gaps: list[int] = []

    async def fake_detect_gaps(audio_path, sentences, *, core_start_ms, core_end_ms, max_gaps=3, **_kwargs):
        seen_max_gaps.append(max_gaps)
        if audio_path.name == "chunk_000.mp3":
            # Pretend ASR dropped 50..58s inside the chunk.
            return [(50_000, 58_000)]
        return []

    async def fake_slice_local(input_audio, start_sec, duration_sec, output_audio, **_kwargs):
        slice_calls.append((start_sec, duration_sec))
        output_audio.parent.mkdir(parents=True, exist_ok=True)
        output_audio.write_bytes(b"ID3gap")
        return output_audio

    monkeypatch.setattr(pipeline_mod, "detect_uncovered_speech_gaps_async", fake_detect_gaps)
    monkeypatch.setattr(pipeline_mod, "slice_local_audio_chunk_async", fake_slice_local)

    class GapASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            if "_gap_" in audio_path.name:
                # Gap slice started at 47s (50s - 3s); missed sentence sits at +3.2s..+7.5s -> 50.2s..54.5s.
                return [
                    AsrSentence(start_ms=3200, end_ms=7500, text="Recovered tail sentence."),
                ]
            return [
                AsrSentence(start_ms=1000, end_ms=4000, text="Opening sentence."),
            ]

        async def close(self):
            return None

    class FakeTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [
                BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh=f"译:{s.text}")
                for s in sentences
            ]

        async def close(self):
            return None

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: GapASR(),
            translator_factory=lambda _c: FakeTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=FakeIpcBase,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 897,
            "course_name": "Linear Algebra",
            "segments": [
                {
                    "course_id": 5010,
                    "title": "第1节",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5010.mp4?key=1"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()
        for _ in range(40):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        assert seen_max_gaps == [3]
        assert slice_calls == [(47.0, 13.0)]  # [50-3, min(60, 58+3)] = [47, 60]

        cache_dir = tmp_path / "data" / "cache" / "tecl_897_5010"
        asr_items = json.loads((cache_dir / "asr.json").read_text(encoding="utf-8"))
        assert [s["text"] for s in asr_items] == ["Opening sentence.", "Recovered tail sentence."]
        assert asr_items[1]["start_ms"] == 50200
        assert asr_items[1]["end_ms"] == 54500
        ass_text = (cache_dir / "bilingual.ass").read_text(encoding="utf-8-sig")
        assert "Recovered tail sentence." in ass_text


def test_pipeline_concurrent_streaming_flushes_subtitles_without_faking_coverage(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    cfg.pipeline.translation_batch_size = 2
    cfg.pipeline.llm_max_concurrency = 2
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    _patch_fake_pipeline_media(monkeypatch, duration_sec=60.0)

    ipcs: list[FakeIpcBase] = []
    batch0_done = threading.Event()
    allow_batch1 = threading.Event()

    class FourSentenceASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            return [
                AsrSentence(start_ms=1000, end_ms=2000, text="First line."),
                AsrSentence(start_ms=2000, end_ms=3000, text="Second line."),
                AsrSentence(start_ms=3000, end_ms=4000, text="Third line."),
                AsrSentence(start_ms=4000, end_ms=5000, text="Fourth line."),
            ]

        async def close(self):
            return None

    class StreamingMockCompletions:
        async def create(self, **kwargs):
            payload = json.loads(kwargs["messages"][1]["content"])
            segs = payload["segments"]
            is_batch1 = any("Third" in s["text"] for s in segs)
            if is_batch1:
                await asyncio.to_thread(allow_batch1.wait, 5.0)
            items = [{"i": s["i"], "en": s["text"], "zh": f"中:{s['text']}"} for s in segs]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": items}, ensure_ascii=False)))]
            )

    def make_ipc(pipe):
        inst = FakeIpcBase(pipe)
        ipcs.append(inst)
        return inst

    real_translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=StreamingMockCompletions())),
    )

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: FourSentenceASR(),
            translator_factory=lambda _c: real_translator,
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=make_ipc,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
        )

    cache_dir = tmp_path / "data" / "cache" / "tecl_898_5011"
    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    with TestClient(app) as client:
        payload = {
            "tecl_id": 898,
            "course_name": "Streaming Test",
            "segments": [
                {
                    "course_id": 5011,
                    "title": "第1节",
                    "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5011.mp4?key=1"}],
                }
            ],
        }
        job = client.post("/api/play", json=payload).json()

        # Poll until batch 0 has flushed to bilingual.ass + reloaded mpv while batch 1 is still blocked!
        for _ in range(80):
            ass_path = cache_dir / "bilingual.ass"
            if ass_path.is_file() and "First line." in ass_path.read_text(encoding="utf-8-sig"):
                if ipcs and ipcs[0].reload_calls >= 1:
                    batch0_done.set()
                    break
            time.sleep(0.05)

        assert batch0_done.is_set()
        assert ipcs[0].reload_calls >= 1
        assert not (cache_dir / "meta.json").exists()
        mid_status = client.get(f"/api/jobs/{job['job_id']}").json()
        assert mid_status["covered_seconds"] == 0.0
        assert mid_status["state"] == "playing"

        allow_batch1.set()
        for _ in range(60):
            status = client.get(f"/api/jobs/{job['job_id']}").json()
            if status["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert status["state"] == "completed"
        cues = json.loads((cache_dir / "cues.json").read_text(encoding="utf-8"))
        assert [c["en"] for c in cues] == ["First line.", "Second line.", "Third line.", "Fourth line."]
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["complete"] is True
        assert meta["covered_ranges_ms"] == [[0, 60000]]


def test_pipeline_focuses_mpv_window_on_cache_miss_cache_hit_and_errors(tmp_path, monkeypatch) -> None:
    cfg = _write_test_config(tmp_path, max_concurrency=1, urgent_burst_concurrency=0)
    _patch_fake_pipeline_media(monkeypatch, duration_sec=200.0)

    events: list[str] = []
    focus_calls: list[tuple[object, float]] = []
    should_raise = False

    class EventIpc(FakeIpcBase):
        def seek_absolute(self, seconds: float) -> bool:
            events.append(f"seek:{seconds}")
            return super().seek_absolute(seconds)

        def show_osd(self, text: str, duration_ms: int = 3000) -> bool:
            events.append(f"osd:{text}")
            return super().show_osd(text, duration_ms)

    class SimpleASR:
        async def transcribe_chunk(self, audio_path, language_hints, **_kwargs):
            return [AsrSentence(start_ms=500, end_ms=2000, text="Hello class.")]

        async def close(self):
            return None

    class SimpleTranslator:
        async def refine_and_translate(self, sentences, **_kwargs):
            return [BilingualCue(start_ms=s.start_ms, end_ms=s.end_ms, en=s.text, zh="同学们好。") for s in sentences]

        async def close(self):
            return None

    def fake_focuser(proc, *, timeout: float = 8.0) -> bool:
        focus_calls.append((proc, timeout))
        events.append(f"focus:{timeout}")
        if should_raise:
            raise RuntimeError("boom")
        return True

    def build_test_pipeline(config: AppConfig, root: Path, on_mpv_started):
        return LecturePipeline(
            config=config,
            root_dir=root,
            asr_factory=lambda _c: SimpleASR(),
            translator_factory=lambda _c: SimpleTranslator(),
            mpv_launcher=lambda **_kwargs: FakeProc(),
            ipc_factory=EventIpc,
            on_mpv_started=on_mpv_started,
            start_detector=_zero_start_detector,
            window_focuser=fake_focuser,
        )

    app = create_app(root_dir=tmp_path, config=cfg, pipeline_factory=build_test_pipeline, ephemeral=False)
    cache_dir = tmp_path / "data" / "cache" / "tecl_899_5012"
    payload = {
        "tecl_id": 899,
        "course_name": "Focus Pipeline Test",
        "segments": [
            {
                "course_id": 5012,
                "title": "第1节",
                "streams": [{"view_num": 5, "url": "https://live.sjtu.edu.cn/5012.mp4?key=1"}],
            }
        ],
    }

    with TestClient(app) as client:
        # 1) Cache miss -> focuser called with timeout=5.0
        job1 = client.post("/api/play", json=payload).json()
        for _ in range(60):
            st1 = client.get(f"/api/jobs/{job1['job_id']}").json()
            if st1["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st1["state"] == "completed"
        assert st1["cache_hit"] is False
        assert len(focus_calls) == 1
        assert focus_calls[0][1] == 5.0

        # 2) Cache hit without saved lecture_start_sec (>15s) -> focuser called with timeout=10.0
        events.clear()
        job2 = client.post("/api/play", json=payload).json()
        for _ in range(60):
            st2 = client.get(f"/api/jobs/{job2['job_id']}").json()
            if st2["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st2["state"] == "completed"
        assert st2["cache_hit"] is True
        assert len(focus_calls) == 2
        assert focus_calls[1][1] == 10.0

        # 3) Cache hit with saved lecture_start_sec > 15s -> focuser called BEFORE seek & show_osd
        meta_path = cache_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["lecture_start_sec"] = 120.0
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        events.clear()
        job3 = client.post("/api/play", json=payload).json()
        for _ in range(60):
            st3 = client.get(f"/api/jobs/{job3['job_id']}").json()
            if st3["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st3["state"] == "completed"
        assert st3["cache_hit"] is True
        assert len(focus_calls) == 3
        assert focus_calls[2][1] == 5.0
        assert events[0] == "focus:5.0"
        assert events[1] == "seek:120.0"
        assert events[2].startswith("osd:")

        # 4) Exception inside window_focuser must never fail the job
        should_raise = True
        job4 = client.post("/api/play", json=payload).json()
        for _ in range(60):
            st4 = client.get(f"/api/jobs/{job4['job_id']}").json()
            if st4["state"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert st4["state"] == "completed"
        assert len(focus_calls) == 4
