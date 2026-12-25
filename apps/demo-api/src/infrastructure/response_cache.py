"""同じ質問に、前に作った回答をそのまま返すチャットエンジン

締切の前などに同じ質問が集まったとき、LLM と検索を呼び直さずに答えて、待ち時間と費用を減らす。

回答はメモリに置き、プロセスを終えると消える。教材索引・モデル・システムプロンプトは起動時に
決まるため、どれかを変えれば必ず再起動が入り、古い索引で作った回答が残ることはない。
"""

import unicodedata
from collections import OrderedDict
from collections.abc import AsyncIterator

from quri_chat_core.application.chat_engine import ChatEngine
from quri_chat_core.application.chat_engine_event import ChatEngineEvent, TokenUsage
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument

type _CacheKey = tuple[str, ResolvedScope | None]


def _normalize(message: str) -> str:
    """全角・半角と空白の数の違いをそろえる。言い換えは同じ質問とみなさない（取り違えを防ぐ）"""
    return " ".join(unicodedata.normalize("NFKC", message).split())


class CachingChatEngine:
    """会話の最初の質問に限って回答を残し、同じ質問が来たら LLM を呼ばずに返す

    会話の続きの質問は、それまでのやりとりで答えが変わるため対象にしない。教材の引用が
    付かなかった回答も残さない（「見つかりませんでした」を、ほかの受講生に配り続けないため）。
    """

    def __init__(self, engine: ChatEngine, *, max_entries: int):
        self._engine = engine
        self._max_entries = max_entries
        self._answers: OrderedDict[_CacheKey, tuple[ChatEngineEvent, ...]] = OrderedDict()

    async def stream_response(
        self,
        message: str,
        history: tuple[Message, ...],
        resolved_scope: ResolvedScope | None = None,
    ) -> AsyncIterator[ChatEngineEvent]:
        """回答のイベントを返す。残してある回答なら、トークン使用量だけを 0 に置き換える"""
        if history:
            async for event in self._engine.stream_response(message, history, resolved_scope):
                yield event
            return

        key = (_normalize(message), resolved_scope)
        cached = self._answers.get(key)
        if cached is not None:
            self._answers.move_to_end(key)
            for event in cached:
                yield (
                    TokenUsage(input_tokens=0, output_tokens=0)
                    if isinstance(event, TokenUsage)
                    else event
                )
            return

        events: list[ChatEngineEvent] = []
        async for event in self._engine.stream_response(message, history, resolved_scope):
            events.append(event)
            yield event
        # エラーや切断で途中で終わった回答は、ここまで来ないので残らない
        if any(isinstance(event, SourceDocument) for event in events):
            self._answers[key] = tuple(events)
            self._answers.move_to_end(key)
            if len(self._answers) > self._max_entries:
                self._answers.popitem(last=False)
