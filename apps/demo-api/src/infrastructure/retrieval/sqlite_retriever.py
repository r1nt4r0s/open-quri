"""index.sqlite に対するローカル検索（Retriever 実装）

matsuolab/quri の検索ツールの挙動仕様をもとに、並べ方を変えている:

- keyword 検索: トークン OR マッチ、score は 1.0 固定（`PostgresKeywordSearchTool` と同じ）。
  並び順は一致した語の数ではなく、語の珍しさの合計で決め、資料名の一致も数える。
  教材の本文には回の番号が書かれていないことが多く、本文だけでは目当ての回を選べないため。
- vector 検索: 総当たりコサイン類似度。チャンク一致をブロック全文に展開し（Small-to-Big）、
  同じブロックは 1 件にまとめる。質問と資料名の回の番号が一致した教材を優先する。
- visible でない教材は結果から除かず、件数を抑える（`_select_blocks`）。出典表示の境界は
  エンジン側（matsuolab/quri の infra/CLAUDE.md "Chat RAG: visible Semantics" 参照）。
- scope ヒット 0 件でも scope なしで再検索しない（認可境界を越えた漏洩を防ぐポリシー）。
"""

import asyncio
import logging
import math
import re
import shlex
import sqlite3
import threading
from array import array
from collections.abc import Iterable, Sequence
from typing import Any
from uuid import UUID

from quri_chat_core.domain.retrieval import RetrievedBlock

from src.infrastructure.embeddings import Embedder

logger = logging.getLogger(__name__)

_MAX_WORDS = 8

# 表示できる教材が足りているときに、結果に残す非表示の教材（文字起こしなど）の件数。
# 引用に出せない教材に枠を使わせず、そこにしか答えがない質問のために 1 件は残す
_MAX_HIDDEN_BLOCKS = 1

_LECTURE_NUMBER = re.compile(r"(第\s*\d+\s*回)")

# 質問と資料名の回の番号が一致した教材の類似度に足す値。本文の埋め込みには回の番号が
# 入らないため、内容の似た別の回に負ける。内容のかけ離れた教材を上げない大きさにとどめる
_LECTURE_NUMBER_BONUS = 0.1


def _tokenize(query: str) -> list[str]:
    """クエリ文字列をトークンに分解する。

    ダブルクォートで囲まれた部分はフレーズとして保持する。「第5回宿題」のように回の番号と
    つながった語は、資料名の書き方（「第5回_宿題」など）によらず一致するよう番号の前後で分ける。
    不正なクォートの場合は素朴な空白分割にフォールバックする。
    """
    lex = shlex.shlex(query, posix=True)
    lex.quotes = '"'
    lex.escape = ""
    lex.whitespace_split = True
    try:
        raw = list(lex)
    except ValueError:
        raw = query.split()
    tokens = [part.strip() for t in raw for part in _LECTURE_NUMBER.split(t)]
    return list(dict.fromkeys(t for t in tokens if t))[:_MAX_WORDS]


def _lecture_numbers(text: str) -> set[int]:
    """文中の「第N回」の N を集める"""
    return {int(re.sub(r"\D", "", number)) for number in _LECTURE_NUMBER.findall(text)}


def _escape_like(token: str) -> str:
    """LIKE 検索用に特殊文字をエスケープする（ESCAPE '\\' と組み合わせて使用）"""
    token = token.replace("\\", "\\\\")
    token = token.replace("%", "\\%")
    token = token.replace("_", "\\_")
    return token


def _embedding_to_blob(embedding: list[float]) -> bytes:
    """埋め込みベクトルを float32 リトルエンディアン BLOB に変換する"""
    return array("f", embedding).tobytes()


def _blob_to_embedding(blob: bytes) -> array:
    """BLOB を float32 配列に復元する"""
    a = array("f")
    a.frombytes(blob)
    return a


def _cosine_similarity(query: list[float], target: array) -> float:
    """コサイン類似度。OpenAI 埋め込みは単位ベクトルだが、次元数を減らした Gemini 埋め込みや
    フェイク埋め込みは単位ベクトルではないため、正規化込みで計算する。"""
    dot = 0.0
    q_norm = 0.0
    t_norm = 0.0
    for q, t in zip(query, target, strict=True):
        dot += q * t
        q_norm += q * q
        t_norm += t * t
    if q_norm == 0.0 or t_norm == 0.0:
        return 0.0
    return dot / ((q_norm**0.5) * (t_norm**0.5))


# モデルが検索を 2 つ同時に呼ぶと、別のスレッドから同じ接続に問い合わせる。
# 1 本の接続では結果が混ざるため、読み終わるまで順番に使う
_index_lock = threading.Lock()


def _fetch_all(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    with _index_lock:
        return conn.execute(sql, params).fetchall()


_BLOCK_COLUMNS = """
    b.id            AS block_id,
    b.content       AS content,
    b.page_number   AS page_number,
    m.id            AS material_id,
    m.title         AS title,
    m.visible       AS visible,
    m.file_name     AS file_name,
    m.course_slug   AS course_slug,
    m.lecture_slug  AS lecture_slug
"""


def _row_to_block(
    row: sqlite3.Row, *, retrieval_source: str, score: float, content: str | None = None
) -> RetrievedBlock:
    return RetrievedBlock(
        block_id=UUID(row["block_id"]),
        content=content if content is not None else row["content"],
        retrieval_source=retrieval_source,  # type: ignore[arg-type]
        title=row["title"],
        material_id=UUID(row["material_id"]),
        visible=bool(row["visible"]),
        source_uri=row["file_name"],
        score=score,
        page_number=row["page_number"],
        course_slug=row["course_slug"],
        lecture_slug=row["lecture_slug"],
    )


def _select_blocks(ranked: Iterable[RetrievedBlock], top_k: int) -> list[RetrievedBlock]:
    """順位の高い順に top_k 件を選ぶ。同じブロックは 1 件にまとめ、非表示の教材は件数を抑える。

    表示できる教材だけで足りなければ、抑えた非表示の教材で残りの枠を埋める。
    """
    selected: list[tuple[int, RetrievedBlock]] = []
    held_back: list[tuple[int, RetrievedBlock]] = []
    seen: set[UUID] = set()
    hidden_count = 0
    for rank, block in enumerate(ranked):
        if len(selected) == top_k:
            break
        if block.block_id in seen:
            continue
        seen.add(block.block_id)
        if not block.visible:
            if hidden_count == _MAX_HIDDEN_BLOCKS:
                held_back.append((rank, block))
                continue
            hidden_count += 1
        selected.append((rank, block))
    selected += held_back[: top_k - len(selected)]
    return [block for _, block in sorted(selected, key=lambda pair: pair[0])]


class SqliteKeywordRetriever:
    """LIKE による教材キーワード検索"""

    def __init__(self, conn: sqlite3.Connection, *, top_k: int = 5):
        self._conn = conn
        self._top_k = top_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        return await asyncio.to_thread(self._search_sync, query, course_slug, lecture_slug)

    def _search_sync(
        self,
        query: str,
        course_slug: str | None,
        lecture_slug: str | None,
    ) -> list[RetrievedBlock]:
        words = _tokenize(query)
        if not words:
            logger.info("キーワード検索完了: query=%r, 件数=%d", query, 0)
            return []

        content_hits = [f"b.content LIKE ?{i} ESCAPE '\\'" for i in range(1, len(words) + 1)]
        title_hits = [f"m.title LIKE ?{i} ESCAPE '\\'" for i in range(1, len(words) + 1)]
        params: list[Any] = [f"%{_escape_like(word)}%" for word in words]
        hit_columns = ", ".join(
            f"{content} AS content_hit_{i}, {title} AS title_hit_{i}"
            for i, (content, title) in enumerate(zip(content_hits, title_hits, strict=True))
        )
        sql = f"""
            SELECT {_BLOCK_COLUMNS}, {hit_columns}
            FROM blocks b
            INNER JOIN materials m ON m.id = b.material_id
            WHERE ({" OR ".join(content_hits + title_hits)})
        """
        if course_slug:
            params.append(course_slug)
            sql += f" AND m.course_slug = ?{len(params)}"
        if lecture_slug:
            params.append(lecture_slug)
            sql += f" AND m.lecture_slug = ?{len(params)}"
        # 同点なら教材の先頭に近いブロックを先にする（概要の表などは先頭にあるため）
        sql += " ORDER BY b.rowid"

        rows = _fetch_all(self._conn, sql, params)
        scores = self._scores(rows, len(words))
        ranked = [
            row
            for _, row in sorted(
                zip(scores, rows, strict=True), key=lambda pair: pair[0], reverse=True
            )
        ]
        results = _select_blocks(
            (_row_to_block(row, retrieval_source="keyword", score=1.0) for row in ranked),
            self._top_k,
        )
        logger.info("キーワード検索完了: query=%r, 件数=%d", query, len(results))
        return results

    def _scores(self, rows: list[sqlite3.Row], word_count: int) -> list[float]:
        """一致した語の珍しさ（IDF）を、本文と資料名のそれぞれで合計する"""
        total = _fetch_all(self._conn, "SELECT COUNT(*) FROM blocks")[0][0]
        weights: list[float] = []
        for i in range(word_count):
            matched = sum(1 for row in rows if row[f"content_hit_{i}"] or row[f"title_hit_{i}"])
            weights.append(math.log(1 + total / matched) if matched else 0.0)
        return [
            sum(
                weight * (row[f"content_hit_{i}"] + row[f"title_hit_{i}"])
                for i, weight in enumerate(weights)
            )
            for row in rows
        ]


class SqliteVectorRetriever:
    """総当たりコサイン類似度による教材ベクトル検索（Small-to-Big 込み）"""

    def __init__(self, conn: sqlite3.Connection, embedder: Embedder, *, top_k: int = 5):
        self._conn = conn
        self._embedder = embedder
        self._top_k = top_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        logger.info(
            "RAG 検索開始: query=%r, course=%s, lecture=%s, top_k=%d",
            query,
            course_slug,
            lecture_slug,
            self._top_k,
        )
        embedding = await self._embedder.embed(query)
        results = await asyncio.to_thread(
            self._search_sync, embedding, _lecture_numbers(query), course_slug, lecture_slug
        )
        logger.info("RAG 検索完了: returned=%d", len(results))
        return results

    def _search_sync(
        self,
        embedding: list[float],
        asked_lectures: set[int],
        course_slug: str | None,
        lecture_slug: str | None,
    ) -> list[RetrievedBlock]:
        params: list[Any] = []
        sql = f"""
            SELECT {_BLOCK_COLUMNS}, c.chunk_text AS chunk_text, c.embedding AS embedding
            FROM chunks c
            INNER JOIN blocks b ON b.id = c.block_id
            INNER JOIN materials m ON m.id = b.material_id
            WHERE 1 = 1
        """
        # scope ヒット 0 件で scope-less に再検索すると認可境界を越えた漏洩を起こすため、
        # ここでは fallback せず空結果のままにする。
        if course_slug:
            sql += " AND m.course_slug = ?"
            params.append(course_slug)
        if lecture_slug:
            sql += " AND m.lecture_slug = ?"
            params.append(lecture_slug)

        # (並べ方に使う値, 類似度, 行)
        scored: list[tuple[float, float, sqlite3.Row]] = []
        for row in _fetch_all(self._conn, sql, params):
            score = _cosine_similarity(embedding, _blob_to_embedding(row["embedding"]))
            asked = not asked_lectures.isdisjoint(_lecture_numbers(row["title"]))
            scored.append((score + (_LECTURE_NUMBER_BONUS if asked else 0.0), score, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Small-to-Big: チャンク一致をブロック全文（blocks.content）に展開して返す
        return _select_blocks(
            (
                _row_to_block(row, retrieval_source="vector", score=score)
                for _, score, row in scored
            ),
            self._top_k,
        )
