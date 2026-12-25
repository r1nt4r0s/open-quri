"""応答キャッシュのテスト"""

import sqlite3
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from quri_chat_core.application.chat_engine_event import ChatEngineEvent, TextDelta, TokenUsage
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument

from src.config import AgentSettings
from src.infrastructure.response_cache import CachingChatEngine
from src.main import create_app

_CITATION = SourceDocument(
    source_type="material",
    media_type="text/markdown",
    title="第3回_宿題",
    excerpt="docstring を書く",
    material_id=uuid4(),
)
_GROUNDED: tuple[ChatEngineEvent, ...] = (
    TextDelta(content="docstring を"),
    TextDelta(content="書きます。"),
    _CITATION,
    TokenUsage(input_tokens=1000, output_tokens=50),
)
_SCOPE_3 = ResolvedScope("aie", "AIエンジニアリング", "lec03", "第3回")
_SCOPE_5 = ResolvedScope("aie", "AIエンジニアリング", "lec05", "第5回")


class _FakeEngine:
    """呼ばれた質問を記録し、決めたイベントを返す"""

    def __init__(self, events: Sequence[ChatEngineEvent], *, error: Exception | None = None):
        self.asked: list[str] = []
        self._events = events
        self._error = error

    async def stream_response(
        self,
        message: str,
        history: tuple[Message, ...],  # noqa: ARG002
        resolved_scope: ResolvedScope | None = None,  # noqa: ARG002
    ) -> AsyncIterator[ChatEngineEvent]:
        self.asked.append(message)
        for event in self._events:
            yield event
        if self._error is not None:
            raise self._error


async def _ask(
    engine: CachingChatEngine,
    message: str = "第3回の宿題は？",
    history: tuple[Message, ...] = (),
    scope: ResolvedScope | None = None,
) -> list[ChatEngineEvent]:
    return [event async for event in engine.stream_response(message, history, scope)]


async def test_同じ質問の2回目はエンジンを呼ばずに同じ回答と引用を返す() -> None:
    inner = _FakeEngine(_GROUNDED)
    engine = CachingChatEngine(inner, max_entries=10)

    first = await _ask(engine)
    second = await _ask(engine)

    assert inner.asked == ["第3回の宿題は？"]
    assert second[:-1] == first[:-1]


async def test_キャッシュから返した回答のトークン使用量は0になる() -> None:
    engine = CachingChatEngine(_FakeEngine(_GROUNDED), max_entries=10)

    first = await _ask(engine)
    second = await _ask(engine)

    assert first[-1] == TokenUsage(input_tokens=1000, output_tokens=50)
    assert second[-1] == TokenUsage(input_tokens=0, output_tokens=0)


async def test_前後の空白と全角半角の違いは同じ質問とみなす() -> None:
    inner = _FakeEngine(_GROUNDED)
    engine = CachingChatEngine(inner, max_entries=10)

    await _ask(engine, "第3回の宿題は?")
    await _ask(engine, "  第３回の宿題は？\n")

    assert len(inner.asked) == 1


async def test_会話の続きの質問はキャッシュしない() -> None:
    inner = _FakeEngine(_GROUNDED)
    engine = CachingChatEngine(inner, max_entries=10)
    earlier = Message(
        id=MessageId(value=uuid4()),
        role=MessageRole.USER,
        content="第3回について",
        sent_at=datetime.now(UTC),
    )

    await _ask(engine)
    await _ask(engine, history=(earlier,))
    await _ask(engine, history=(earlier,))

    assert len(inner.asked) == 3


async def test_開いている講義が違えば別の質問として扱う() -> None:
    inner = _FakeEngine(_GROUNDED)
    engine = CachingChatEngine(inner, max_entries=10)

    await _ask(engine, "この回の宿題は？", scope=_SCOPE_3)
    await _ask(engine, "この回の宿題は？", scope=_SCOPE_5)

    assert len(inner.asked) == 2


async def test_引用のない回答は残さず次も作り直す() -> None:
    inner = _FakeEngine((TextDelta(content="見つかりませんでした。"), TokenUsage(10, 5)))
    engine = CachingChatEngine(inner, max_entries=10)

    await _ask(engine)
    await _ask(engine)

    assert len(inner.asked) == 2


async def test_途中でエラーになった回答は残さない() -> None:
    inner = _FakeEngine(_GROUNDED[:3], error=RuntimeError("429"))
    engine = CachingChatEngine(inner, max_entries=10)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="429"):
            await _ask(engine)

    assert len(inner.asked) == 2


async def test_上限を超えたら最後に使ってから最も長くたった回答を捨てる() -> None:
    inner = _FakeEngine(_GROUNDED)
    engine = CachingChatEngine(inner, max_entries=2)

    await _ask(engine, "A")
    await _ask(engine, "B")
    await _ask(engine, "A")
    await _ask(engine, "C")
    await _ask(engine, "A")
    await _ask(engine, "B")

    assert inner.asked == ["A", "B", "C", "B"]


@pytest.mark.parametrize(
    ("max_entries", "expected_calls"), [(0, 2), (10, 1)], ids=["既定は無効", "件数を決めると有効"]
)
async def test_APIではRESPONSE_CACHE_MAX_ENTRIESで有効にする(
    max_entries: int,
    expected_calls: int,
    agent_settings: AgentSettings,
    index_conn: sqlite3.Connection,
) -> None:
    inner = _FakeEngine(_GROUNDED)
    settings = agent_settings.model_copy(update={"response_cache_max_entries": max_entries})
    app = create_app(settings, chat_engine=inner, index_conn=index_conn)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as c:
        bodies = [
            (
                await c.post(
                    "/v1/chat", json={"message": "第3回の宿題は？", "request_token": str(uuid4())}
                )
            ).text
            for _ in range(2)
        ]

    assert len(inner.asked) == expected_calls
    assert all("第3回_宿題" in body for body in bodies)
