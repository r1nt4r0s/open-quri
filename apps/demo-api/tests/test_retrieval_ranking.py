"""検索結果の並べ方のテスト（資料名の照合・珍しい語の重みづけ・表示できる教材の優先）"""

import json
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import pytest

from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import connect_index
from src.infrastructure.retrieval.sqlite_retriever import (
    SqliteKeywordRetriever,
    SqliteVectorRetriever,
)
from tests.conftest import FakeEmbedder

# 教材 1 つ: (資料名, 本文, 表示できるか)
Material = tuple[str, str, bool]
BuildConn = Callable[[list[Material]], Awaitable[sqlite3.Connection]]


@pytest.fixture
async def build_conn(tmp_path: Path) -> AsyncIterator[BuildConn]:
    opened: list[sqlite3.Connection] = []

    async def _build(materials: list[Material]) -> sqlite3.Connection:
        materials_dir = tmp_path / f"materials-{len(opened)}"
        materials_dir.mkdir()
        entries = []
        for i, (title, text, visible) in enumerate(materials):
            (materials_dir / f"{i}.md").write_text(text, encoding="utf-8")
            entries.append({"title": title, "file": f"{i}.md", "visible": visible})
        lecture = {"slug": "all", "title": "講義", "materials": entries}
        manifest = {"courses": [{"slug": "aie", "title": "講座", "lectures": [lecture]}]}
        (materials_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        path = tmp_path / f"index-{len(opened)}.sqlite"
        await build_index(materials_dir, path, FakeEmbedder())
        conn = connect_index(path)
        opened.append(conn)
        return conn

    yield _build
    for conn in opened:
        conn.close()


class TestKeywordRanking:
    async def test_本文に回の番号がなくても資料名の一致で目当ての回が先頭になる(
        self, build_conn: BuildConn
    ) -> None:
        conn = await build_conn(
            [
                ("第5回_宿題資料", "基礎では検索件数を変えて比べる。", True),
                ("第6回_演習資料", "第5回の宿題の基礎を振り返る。", True),
            ]
        )

        results = await SqliteKeywordRetriever(conn).search("第5回 宿題 基礎")

        assert results[0].title == "第5回_宿題資料"

    async def test_回の番号と語がつながった検索語でも資料名と一致する(
        self, build_conn: BuildConn
    ) -> None:
        conn = await build_conn(
            [
                ("第5回_宿題資料", "検索件数を変えて比べる。", True),
                ("第6回_宿題資料", "ツールを公開する。", True),
            ]
        )

        results = await SqliteKeywordRetriever(conn).search("第5回宿題")

        assert results[0].title == "第5回_宿題資料"

    async def test_ありふれた語が資料名にある教材より検索語がそろう教材を先にする(
        self, build_conn: BuildConn
    ) -> None:
        conn = await build_conn(
            [
                ("第3回_宿題資料", "宿題ではツールを作る。", True),
                ("初回案内", "宿題の締切を示す。", True),
                ("講義資料", "学習率を扱う。", True),
            ]
        )

        results = await SqliteKeywordRetriever(conn).search("宿題 締切")

        assert results[0].title == "初回案内"

    async def test_多くの教材に出る語より珍しい語の一致を優先する(
        self, build_conn: BuildConn
    ) -> None:
        common = [(f"資料{i}", "講義の宿題について説明する。", True) for i in range(6)]
        conn = await build_conn([("目当て", "量子化を扱う。", True), *common])

        results = await SqliteKeywordRetriever(conn).search("講義 宿題 量子化")

        assert results[0].title == "目当て"


class TestVisibleFirst:
    async def test_非表示の教材が上位を占めても表示できる教材に枠を譲る(
        self, build_conn: BuildConn
    ) -> None:
        hidden = [(f"文字起こし{i}", "提出 締切 案内", False) for i in range(5)]
        visible = [(f"資料{i}", "締切を示す。", True) for i in range(4)]
        conn = await build_conn([*hidden, *visible])

        results = await SqliteKeywordRetriever(conn, top_k=5).search("提出 締切 案内")

        assert [r.visible for r in results].count(True) == 4
        # 文字起こしにしか答えがない質問のために、いちばん合うものは残す
        assert [r.visible for r in results].count(False) == 1

    async def test_表示できる教材が足りなければ非表示の教材で枠を埋める(
        self, build_conn: BuildConn
    ) -> None:
        hidden = [(f"文字起こし{i}", "提出 締切", False) for i in range(3)]
        conn = await build_conn([*hidden, ("資料", "締切を示す。", True)])

        results = await SqliteKeywordRetriever(conn, top_k=5).search("提出 締切")

        assert len(results) == 4

    async def test_ベクトル検索でも非表示の教材は表示できる教材に枠を譲る(
        self, build_conn: BuildConn
    ) -> None:
        text = "最終課題の提出の締切を案内する。"
        hidden = [(f"文字起こし{i}", text, False) for i in range(3)]
        visible = [(f"資料{i}", text + "補足の説明もある。", True) for i in range(3)]
        conn = await build_conn([*hidden, *visible])

        results = await SqliteVectorRetriever(conn, FakeEmbedder(), top_k=3).search(text)

        assert [r.visible for r in results].count(True) == 2


class TestVectorLectureNumber:
    async def test_意味が近くても別の回の教材より質問した回の教材を先にする(
        self, build_conn: BuildConn
    ) -> None:
        base = "宿題の実装では、演習で作ったツールに機能を足し、動作を確かめてから提出するために"
        conn = await build_conn(
            [
                ("第3回_宿題資料", base + "ファイルを直す。", True),
                ("第8回_宿題資料", base + "関数を直す。", True),
            ]
        )

        results = await SqliteVectorRetriever(conn, FakeEmbedder()).search(
            f"第 8 回 {base}ファイルを直す。"
        )

        assert results[0].title == "第8回_宿題資料"

    async def test_回の番号が同じだけで内容の遠い教材は先にしない(
        self, build_conn: BuildConn
    ) -> None:
        conn = await build_conn(
            [
                ("第8回_付録", "recipe for baking bread and butter cookies", True),
                ("最終課題", "提出の締切と提出物の一覧を示す", True),
            ]
        )

        results = await SqliteVectorRetriever(conn, FakeEmbedder()).search(
            "第8回で聞いた提出の締切と提出物の一覧"
        )

        assert results[0].title == "最終課題"


class TestVectorDeduplication:
    async def test_同じブロックの複数のチャンクが一致しても1件にまとめる(
        self, build_conn: BuildConn
    ) -> None:
        long_text = "".join(f"学習率の説明その{i}では収束の速さを扱う。" for i in range(20))
        conn = await build_conn(
            [("長い資料", long_text, True), ("別の資料", "評価の話をする。", True)]
        )

        results = await SqliteVectorRetriever(conn, FakeEmbedder(), top_k=2).search(
            "学習率の説明では収束の速さを扱う"
        )

        assert [r.title for r in results] == ["長い資料", "別の資料"]
