"""Tests for PPT OCR context selection, subtitle text sanitizer, and hardened LLM translation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from sjtu_mpv_sub.models import AsrSentence, PptSlice
from sjtu_mpv_sub.translator import (
    AsyncPriorityLimiter,
    LLMTranslator,
    build_ppt_context,
    collect_ppt_ocr_text,
    is_chinese_spoken,
    parse_llm_items,
    sanitize_subtitle_text,
    validate_translated_batch,
)


def test_build_ppt_context_includes_active_and_window_slices() -> None:
    slices = [
        PptSlice(seek_sec=10.0, ocr_text="Intro slide", keywords=["Intro"]),
        PptSlice(seek_sec=150.0, ocr_text="Eigenvalue decomposition Ax = lambda x", keywords=["Eigenvalue", "Matrix"]),
        PptSlice(seek_sec=240.0, ocr_text="Orthogonal diagonalization", keywords=["Matrix", "Orthogonal"]),
        PptSlice(seek_sec=900.0, ocr_text="Unrelated future chapter", keywords=["Future"]),
    ]
    ctx = build_ppt_context(slices, chunk_start_sec=180.0, chunk_end_sec=420.0)
    assert "Eigenvalue" in ctx
    assert "Orthogonal diagonalization" in ctx
    assert "Intro slide" not in ctx
    assert "Unrelated future chapter" not in ctx


def test_collect_ppt_ocr_text_deduplicates_strips_labels_and_truncates() -> None:
    slices = [
        PptSlice(seek_sec=10.0, ocr_text="Intro slide", keywords=["Intro"]),
        PptSlice(seek_sec=150.0, ocr_text="Eigenvalue   decomposition  Ax = lambda x", keywords=["Eigenvalue"]),
        PptSlice(seek_sec=210.0, ocr_text="Eigenvalue decomposition Ax = lambda x", keywords=["Duplicate"]),
        PptSlice(seek_sec=240.0, ocr_text="Orthogonal diagonalization", keywords=["Orthogonal"]),
        PptSlice(seek_sec=900.0, ocr_text="Unrelated future chapter", keywords=["Future"]),
    ]
    ocr = collect_ppt_ocr_text(slices, chunk_start_sec=180.0, chunk_end_sec=420.0)
    assert ocr == "Eigenvalue decomposition Ax = lambda x Orthogonal diagonalization"
    assert "PPT Keywords" not in ocr
    assert "PPT OCR" not in ocr
    assert "[150s]" not in ocr
    assert "Intro slide" not in ocr
    assert "Unrelated future chapter" not in ocr

    bounded = collect_ppt_ocr_text(slices, chunk_start_sec=180.0, chunk_end_sec=420.0, max_chars=42)
    assert len(bounded) <= 42
    assert bounded == "Eigenvalue decomposition Ax = lambda x"


def test_parse_llm_items_strips_fences_and_repairs_latex_escapes() -> None:
    raw = """```json
    {"items": [{"i": 0, "en": "Clean text", "zh": "$\\lambda^2$ 特征值"}]}
    ```"""
    parsed = parse_llm_items(raw)
    assert parsed == {0: ("Clean text", r"$\lambda^2$ 特征值")}


def test_sanitize_subtitle_text_cleans_latex_markdown_and_control_chars() -> None:
    assert sanitize_subtitle_text("即 $\\lambda^2 + \\frac{R}{L}\\lambda + \\frac{1}{LC} = 0$。", is_zh=True) == "即 λ² + R/Lλ + 1/(LC) = 0。"
    assert sanitize_subtitle_text("求导 $\\frac{d}{dt} x$。") == "求导 d/dt x。"
    assert sanitize_subtitle_text("所以是 $\\\\\\text{det}(\\\\lambda I - A)$。", is_zh=True) == "所以是 det(λ I - A)。"
    assert sanitize_subtitle_text("Write **bold** and `code` with √(4L/C).") == "Write bold and code with √(4L/C)."
    assert sanitize_subtitle_text("关于 $\x08oldsymbol{\x08eta}$（相位）。", is_zh=True) == "关于 oldsymboleta（相位）。"
    assert sanitize_subtitle_text("Set {x | x > 0} and \\{1, 2\\}") == "Set {x | x > 0} and {1, 2}"


def test_sanitize_subtitle_text_handles_multi_char_scripts_and_preserves_identifiers() -> None:
    assert sanitize_subtitle_text("那么我们就知道有 2^10 个地址。", is_zh=True) == "那么我们就知道有 2¹⁰ 个地址。"
    assert (
        sanitize_subtitle_text("$2^10$, 2^{10}, 2^(10), 2^(n - 1), 10^-3, P^-1, 2^-n, 2^10-1, 2^10.")
        == "2¹⁰, 2¹⁰, 2¹⁰, 2ⁿ⁻¹, 10⁻³, P⁻¹, 2⁻ⁿ, 2¹⁰-1, 2¹⁰."
    )
    assert (
        sanitize_subtitle_text("10^2.5, 10^12.5, 10^-12.5, 2^num, e^ix, 2^n_bits, e^(iωt), A ^ 1")
        == "10^2.5, 10^12.5, 10^-12.5, 2^num, e^ix, 2^n_bits, e^(iωt), A ^ 1"
    )
    assert (
        sanitize_subtitle_text("x_10, log_2(1024), 1010_2, c_1x_1(t), R_1^2, δ_ij, A_ii, 2x_n, x_{2n + 1}")
        == "x₁₀, log₂(1024), 1010₂, c₁x₁(t), R₁², δᵢⱼ, Aᵢᵢ, 2xₙ, x₂ₙ₊₁"
    )
    assert (
        sanitize_subtitle_text("V_in, V_min, V_max, data_in, reset_n, foo_10_bar, x_12.5, ECE2150J_C13")
        == "V_in, V_min, V_max, data_in, reset_n, foo_10_bar, x_12.5, ECE2150J_C13"
    )


def test_validate_translated_batch_catches_defects_and_ignores_cjk_src_for_drift() -> None:
    batch = [
        AsrSentence(start_ms=0, end_ms=1000, text="We have real and repeated roots"),
        AsrSentence(start_ms=1000, end_ms=2000, text="of the characteristic equation."),
    ]
    assert any("punctuation_stub" in r for r in validate_translated_batch(batch, {0: ("We have real and repeated roots", "特征方程有实数重根"), 1: ("of the characteristic equation.", "。")}))
    assert any("meta_or_cot_leak" in r for r in validate_translated_batch(batch[:1], {0: ("We have real and repeated roots", "我们有实数重根。（注：此处可能为口误）")}))
    assert any("editorial_placeholder" in r for r in validate_translated_batch(batch[:1], {0: ("[Background noise/Unrelated conversation]", "[背景噪音/无关对话]")}))

    # CJK / code-switched ASR input must NOT false-positive on English drift check.
    cjk_batch = [AsrSentence(start_ms=0, end_ms=2000, text="这个 matrix 的 eigenvalue 是多少")]
    assert validate_translated_batch(cjk_batch, {0: ("What is the eigenvalue of this matrix?", "这个矩阵的特征值是多少？")}) == []


def test_validate_translated_batch_catches_hallucination_collapse_and_single_severe_drift() -> None:
    short_batch = [AsrSentence(start_ms=0, end_ms=1500, text="OK.")]
    assert any(
        "en_hallucination@0" in r
        for r in validate_translated_batch(
            short_batch,
            {
                0: (
                    "I mean it is completely normal if you think about plugging in the matrix to get zero.",
                    "我的意思是如果代入矩阵得到零这很正常。",
                )
            },
        )
    )

    long_batch = [
        AsrSentence(
            start_ms=0,
            end_ms=4000,
            text="Notice that the minimal polynomial must divide the characteristic polynomial of this matrix.",
        )
    ]
    assert any(
        "en_collapse@0" in r
        for r in validate_translated_batch(long_batch, {0: ("Okay.", "好的。")})
    )

    mixed_batch = [
        AsrSentence(
            start_ms=0,
            end_ms=3000,
            text="Now let us calculate the eigenvalues and eigenvectors of the given three by three matrix.",
        ),
        AsrSentence(start_ms=3000, end_ms=5000, text="So therefore all Jordan blocks have size one."),
    ]
    assert any(
        "en_severe_drift@0" in r
        for r in validate_translated_batch(
            mixed_batch,
            {
                0: (
                    "Please remember to review the second chapter before Friday morning homework.",
                    "请记得在周五早交作业前复习第二章。",
                ),
                1: ("So therefore all Jordan blocks have size one.", "因此所有若尔当块大小为 1。"),
            },
        )
    )

    # Legitimate ASR homophone refinement on a spoken technical line must pass cleanly.
    assert (
        validate_translated_batch(
            [AsrSentence(start_ms=0, end_ms=3000, text="Here we use the Kelly Hamilton theorem to prove the zero matrix.")],
            {0: ("Here we use the Cayley-Hamilton theorem to prove the zero matrix.", "这里我们用凯莱-哈密顿定理证明零矩阵。")},
        )
        == []
    )


@pytest.mark.asyncio
async def test_llm_translator_retries_and_bisects_on_missing_or_shifted_indices() -> None:
    calls: list[dict] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            import json

            calls.append(kwargs)
            payload = json.loads(kwargs["messages"][1]["content"])
            segs = payload["segments"]
            if len(segs) == 4:
                # Both full-batch attempts fail with drifted/missing indices.
                content = '{"items": [{"i": 0, "en": "Completely wrong shifted alpha line one", "zh": "错误1"}, {"i": 1, "en": "Completely wrong shifted beta line two", "zh": "错误2"}, {"i": 2, "en": "Completely wrong shifted gamma line three", "zh": "错误3"}]}'
            else:
                items = [{"i": s["i"], "en": s["text"], "zh": f"译文{s['i']}:{s['text'][:6]}"} for s in segs]
                content = json.dumps({"items": items}, ensure_ascii=False)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    translator = LLMTranslator(api_key="test", base_url="http://localhost", client=fake_client)

    sentences = [
        AsrSentence(start_ms=0, end_ms=1000, text="Now consider the impedance of the circuit."),
        AsrSentence(start_ms=1000, end_ms=2000, text="Notice how inductors oppose rapid current changes."),
        AsrSentence(start_ms=2000, end_ms=3000, text="Meanwhile capacitors resist voltage swings across plates."),
        AsrSentence(start_ms=3000, end_ms=4000, text="Together they determine the resonant frequency."),
    ]
    cues = await translator.refine_and_translate(
        sentences,
        course_name="General Physics",
        glossary=["impedance"],
        ppt_context="PPT OCR: Impedance",
        batch_size=4,
    )
    # 2 failed attempts on size=4, then 2 bisected batches of size=2.
    assert len(calls) == 4
    assert calls[0]["extra_body"] == {"enable_thinking": False}
    assert [c.en for c in cues] == [s.text for s in sentences]
    assert all(c.zh.startswith("译文") for c in cues)


@pytest.mark.asyncio
async def test_llm_translator_single_item_strips_cot_via_no_ppt_retry_and_fallback() -> None:
    calls: list[dict] = []

    class FakeCompletions:
        async def create(self, **kwargs):
            import json

            calls.append(kwargs)
            payload = json.loads(kwargs["messages"][1]["content"])
            if payload["ppt_context"]:
                content = json.dumps(
                    {
                        "items": [
                            {
                                "i": 0,
                                "en": "cosine omega t plus phi where this.",
                                "zh": "等等，PPT OCR有点乱，这里应该是 $V \\cos(\\omega t + \\phi)$ 结合上下文和PPT公式(92)等等，讲师说的是这个振幅……" * 2,
                            }
                        ]
                    },
                    ensure_ascii=False,
                )
            else:
                content = json.dumps(
                    {"items": [{"i": 0, "en": "cosine omega t plus phi where this.", "zh": "cos(ωt + φ)，其中这一项……"}]},
                    ensure_ascii=False,
                )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    translator = LLMTranslator(api_key="test", base_url="http://localhost", client=fake_client)

    cues = await translator.refine_and_translate(
        [AsrSentence(start_ms=0, end_ms=2000, text="cosine omega t plus phi where this.")],
        ppt_context="Noisy OCR [624s]",
        batch_size=1,
    )
    assert len(calls) == 3  # 2 failed attempts with PPT context -> 1 clean retry without PPT OCR
    assert cues[0].zh == "cos(ωt + φ)，其中这一项……"


@pytest.mark.asyncio
async def test_llm_translator_falls_back_cleanly_when_model_returns_empty_items() -> None:
    class EmptyCompletions:
        async def create(self, **_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"items": []}'))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=EmptyCompletions()))
    translator = LLMTranslator(api_key="test", base_url="http://localhost", client=fake_client)

    cues = await translator.refine_and_translate(
        [AsrSentence(start_ms=2500, end_ms=4000, text="Fallback line")],
        ppt_context="",
        batch_size=2,
    )
    assert cues[0].en == "Fallback line"
    assert cues[0].zh == "Fallback line"


def test_is_chinese_spoken_classification() -> None:
    assert is_chinese_spoken("好的，我们今天继续讲微分方程。") is True
    assert is_chinese_spoken("这是 R = 4L/C 的临界条件") is True
    assert is_chinese_spoken("这个 matrix 的 eigenvalue 是多少") is True
    assert is_chinese_spoken("We call this 特征值.") is False
    assert is_chinese_spoken("In Chinese it is 若尔当.") is False
    assert is_chinese_spoken("Now consider the characteristic equation.") is False


@pytest.mark.asyncio
async def test_llm_translator_chinese_spoken_emits_zh_only_and_strips_accidental_en() -> None:
    import json

    calls: list[dict] = []

    class MixedCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            content = json.dumps(
                {
                    "items": [
                        {"i": 0, "en": "", "zh": "好的，今天我们继续讲特征值分解。"},
                        {"i": 1, "en": "Accidental English translation", "zh": "这个矩阵的 eigenvalue 是多少？"},
                        {"i": 2, "en": "Now notice the determinant is zero.", "zh": "现在注意行列式为零。"},
                    ]
                },
                ensure_ascii=False,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=MixedCompletions())),
    )
    sentences = [
        AsrSentence(start_ms=0, end_ms=1500, text="好的今天我们继续讲特征值分解"),
        AsrSentence(start_ms=1500, end_ms=3000, text="这个矩阵的 eigenvalue 是多少"),
        AsrSentence(start_ms=3000, end_ms=5000, text="Now notice the determinant is zero."),
    ]
    cues = await translator.refine_and_translate(sentences, batch_size=12)
    assert len(calls) == 1  # Validated on first pass with zero retries even with en=""
    assert cues[0].en == ""
    assert cues[0].zh == "好的，今天我们继续讲特征值分解。"
    assert cues[1].en == ""
    assert cues[1].zh == "这个矩阵的 eigenvalue 是多少？"
    assert cues[2].en == "Now notice the determinant is zero."
    assert cues[2].zh == "现在注意行列式为零。"


def test_validate_translated_batch_exempts_standalone_function_words_from_punctuation_stub() -> None:
    assert (
        validate_translated_batch(
            [AsrSentence(start_ms=0, end_ms=1000, text="That.")],
            {0: ("that", "……")},
        )
        == []
    )
    assert any(
        "empty@0" in r
        for r in validate_translated_batch(
            [AsrSentence(start_ms=0, end_ms=1000, text="That.")],
            {0: ("that", "   ")},
        )
    )
    assert any(
        "punctuation_stub@0" in r
        for r in validate_translated_batch(
            [AsrSentence(start_ms=0, end_ms=1000, text="Roots.")],
            {0: ("Roots.", "……")},
        )
    )


def test_validate_translated_batch_catches_zh_hallucination_and_adjacent_dup() -> None:
    hallucinated = validate_translated_batch(
        [
            AsrSentence(start_ms=0, end_ms=1000, text="That."),
            AsrSentence(
                start_ms=1200,
                end_ms=5000,
                text="We've got some region on this side that has some permeability and permittivity.",
            ),
        ],
        {
            0: ("that", "这一侧的区域具有某种磁导率和介电常数，而另一侧则具有不同的介电常数和磁导率。"),
            1: (
                "We've got some region on this side that has some permeability and permittivity.",
                "我们这边有一个区域，具有一定的磁导率和介电常数。",
            ),
        },
    )
    assert any("zh_hallucination@0" in r for r in hallucinated)

    adjacent_dup = validate_translated_batch(
        [
            AsrSentence(start_ms=0, end_ms=1000, text="That."),
            AsrSentence(
                start_ms=1200,
                end_ms=5000,
                text="We consider the boundary conditions for Maxwell's equations.",
            ),
        ],
        {
            0: ("that", "我们考虑麦克斯韦边界条件"),
            1: (
                "We consider the boundary conditions for Maxwell's equations.",
                "我们考虑麦克斯韦方程组的边界条件。",
            ),
        },
    )
    assert any("zh_adjacent_dup@0" in r for r in adjacent_dup)

    legit_short = validate_translated_batch(
        [
            AsrSentence(start_ms=0, end_ms=1500, text="So B1 parallel plus B1 perp."),
            AsrSentence(start_ms=1500, end_ms=2500, text="Roots."),
            AsrSentence(start_ms=2500, end_ms=3500, text="Clockwise."),
        ],
        {
            0: ("So B1 parallel plus B1 perp.", "所以是 B1 平行分量加上 B1 垂直分量。"),
            1: ("Roots.", "（指特征方程的）根。"),
            2: ("Clockwise.", "顺时针方向。"),
        },
    )
    assert legit_short == []


def test_validate_translated_batch_catches_traditional_and_rare_non_gb2312_cjk() -> None:
    for bad_zh in ("好的，这只是波的標準形式。", "這之後会发生变化。", "那么，如果我想找到电场节点的位罝，我应该让什么等于零？"):
        reasons = validate_translated_batch(
            [AsrSentence(start_ms=0, end_ms=3000, text="Okay, so this is just standard form for the wave.")],
            {0: ("Okay, so this is just standard form for the wave.", bad_zh)},
        )
        assert any("non_simplified_cjk@0" in r for r in reasons), f"missed {bad_zh}: {reasons}"

    # Legitimate modern Simplified chars outside GB2312 and source-inherited chars must pass.
    assert (
        validate_translated_batch(
            [
                AsrSentence(start_ms=0, end_ms=2000, text="OK, let's check this."),
                AsrSentence(start_ms=2000, end_ms=4000, text="对了啰，王喆同学看这里欸。"),
                AsrSentence(start_ms=4000, end_ms=6000, text="這裡的罝字是原话自带的"),
            ],
            {
                0: ("OK, let's check this.", "好的啰，王喆同学看这里欸。"),
                1: ("", "对了啰，王喆同学看这里欸。"),
                2: ("", "這裡的罝字是原话自带的。"),
            },
        )
        == []
    )


@pytest.mark.asyncio
async def test_llm_translator_retries_on_non_simplified_cjk_and_zh_hallucination() -> None:
    import json

    calls: list[dict] = []

    class RetryCompletions:
        async def create(self, **kwargs):
            calls.append(kwargs)
            payload = json.loads(kwargs["messages"][1]["content"])
            if len(calls) == 1:
                assert "validation_retry_instruction" not in payload
                content = json.dumps(
                    {
                        "items": [
                            {"i": 0, "en": "that", "zh": "这一侧的区域具有某种磁导率和介电常数，而另一侧则具有不同的介电常数和磁导率。"},
                            {"i": 1, "en": "Okay, so this is just standard form for the wave.", "zh": "好的，这只是波的標準形式。"},
                        ]
                    },
                    ensure_ascii=False,
                )
            else:
                assert "validation_retry_instruction" in payload
                content = json.dumps(
                    {
                        "items": [
                            {"i": 0, "en": "that", "zh": "即……"},
                            {"i": 1, "en": "Okay, so this is just standard form for the wave.", "zh": "好的，这只是波的标准形式。"},
                        ]
                    },
                    ensure_ascii=False,
                )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=RetryCompletions())),
    )
    sentences = [
        AsrSentence(start_ms=0, end_ms=1000, text="That."),
        AsrSentence(start_ms=1500, end_ms=4500, text="Okay, so this is just standard form for the wave."),
    ]
    cues = await translator.refine_and_translate(sentences, batch_size=12)
    assert len(calls) == 2
    assert calls[0]["temperature"] == 0.1
    assert calls[1]["temperature"] == 0.2
    assert cues[0].zh == "即……"
    assert cues[1].zh == "好的，这只是波的标准形式。"


@pytest.mark.asyncio
async def test_llm_translator_single_item_fallback_drops_zh_hallucination_but_preserves_rare_chars() -> None:
    import json

    class PersistentHallucinationCompletions:
        async def create(self, **_kwargs):
            content = json.dumps(
                {
                    "items": [
                        {
                            "i": 0,
                            "en": "that",
                            "zh": "这一侧的区域具有某种磁导率和介电常数，而另一侧则具有不同的介电常数和磁导率。",
                        }
                    ]
                },
                ensure_ascii=False,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=PersistentHallucinationCompletions())),
    )
    cues = await translator.refine_and_translate([AsrSentence(start_ms=0, end_ms=1000, text="That.")], ppt_context="", batch_size=1)
    assert cues[0].en == "That."
    assert cues[0].zh == "That."

    class RareNameCompletions:
        async def create(self, **_kwargs):
            content = json.dumps(
                {"items": [{"i": 0, "en": "Professor Tao proposed this.", "zh": "陶哲軒教授提出了这一点。"}]},
                ensure_ascii=False,
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    rare_translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=RareNameCompletions())),
    )
    rare_cues = await rare_translator.refine_and_translate(
        [AsrSentence(start_ms=0, end_ms=2000, text="Professor Tao proposed this.")],
        ppt_context="",
        batch_size=1,
    )
    assert rare_cues[0].zh == "陶哲軒教授提出了这一点。"


@pytest.mark.asyncio
async def test_async_priority_limiter_preempts_and_handles_cancellation() -> None:
    limiter = AsyncPriorityLimiter(1)
    order: list[str] = []

    held_entered = asyncio.Event()
    release_held = asyncio.Event()

    async def holder() -> None:
        async with limiter.acquire(priority=1):
            held_entered.set()
            await release_held.wait()

    async def waiter(name: str, priority: int) -> None:
        async with limiter.acquire(priority=priority):
            order.append(name)

    t_hold = asyncio.create_task(holder())
    await held_entered.wait()

    t_bg1 = asyncio.create_task(waiter("bg1", priority=1))
    t_bg_cancel = asyncio.create_task(waiter("bg_cancel", priority=1))
    await asyncio.sleep(0)
    t_urgent = asyncio.create_task(waiter("urgent", priority=0))
    await asyncio.sleep(0)

    t_bg_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_bg_cancel

    release_held.set()
    await asyncio.gather(t_hold, t_bg1, t_urgent)
    assert order == ["urgent", "bg1"]

    # Ensure no permit leaked after waiter cancellation.
    async with limiter.acquire(priority=1):
        order.append("after")
    assert order == ["urgent", "bg1", "after"]


@pytest.mark.asyncio
async def test_llm_translator_concurrent_streaming_and_initial_prev_context() -> None:
    import json

    limiter = AsyncPriorityLimiter(2)
    in_flight = 0
    peak_in_flight = 0
    seen_prev_contexts: dict[int, list[str]] = {}
    streamed_batches: list[int] = []

    class ConcurrentCompletions:
        async def create(self, **kwargs):
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                payload = json.loads(kwargs["messages"][1]["content"])
                segs = payload["segments"]
                first_text = segs[0]["text"]
                batch_idx = 0 if "Zero" in first_text else (1 if "Two" in first_text else 2)
                seen_prev_contexts[batch_idx] = payload["previous_context_read_only"]

                if batch_idx == 0:
                    await asyncio.sleep(0.08)
                elif batch_idx == 2:
                    await asyncio.sleep(0.04)

                items = [
                    {"i": s["i"], "en": s["text"], "zh": f"中:{s['text']}"}
                    for s in segs
                ]
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": items}, ensure_ascii=False)))]
                )
            finally:
                in_flight -= 1

    translator = LLMTranslator(
        api_key="test",
        base_url="http://localhost",
        client=SimpleNamespace(chat=SimpleNamespace(completions=ConcurrentCompletions())),
    )

    sentences = [
        AsrSentence(start_ms=0, end_ms=1000, text="Zero line."),
        AsrSentence(start_ms=1000, end_ms=2000, text="One line."),
        AsrSentence(start_ms=2000, end_ms=3000, text="Two line."),
        AsrSentence(start_ms=3000, end_ms=4000, text="Three line."),
        AsrSentence(start_ms=4000, end_ms=5000, text="Four line."),
    ]

    async def on_done(batch_idx: int, cues) -> None:
        assert len(cues) >= 1
        streamed_batches.append(batch_idx)

    cues = await translator.refine_and_translate(
        sentences,
        batch_size=2,
        initial_prev_context=["ctx_drop", "ctx_1", "ctx_2", "ctx_3"],
        max_batch_concurrency=3,
        limiter=limiter,
        priority=0,
        on_batch_done=on_done,
    )
    assert peak_in_flight == 2
    assert streamed_batches[0] == 1  # Fast batch 1 streamed before slower batch 0!
    assert set(streamed_batches) == {0, 1, 2}
    assert seen_prev_contexts[0] == ["ctx_1", "ctx_2", "ctx_3"]
    assert seen_prev_contexts[1] == ["ctx_3", "Zero line.", "One line."]
    assert seen_prev_contexts[2] == ["One line.", "Two line.", "Three line."]
    assert [c.en for c in cues] == [s.text for s in sentences]
