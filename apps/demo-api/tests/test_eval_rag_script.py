"""RAG の評価（scripts/eval_rag.py）の採点と集計のテスト"""

import json
from pathlib import Path

import pytest

from scripts.eval_rag import EvalCase, grade, load_cases, summarize


def _trace(
    *, answer: str, cited: list[str], returned: list[tuple[str, bool]], input_tokens: int = 100
) -> dict:
    """採点に使う項目だけを持つトレース"""
    return {
        "answer": answer,
        "citations": [{"title": title} for title in cited],
        "tool_calls": [
            {"results": [{"title": title, "visible": visible} for title, visible in returned]}
        ],
        "elapsed_s": 2.0,
        "usage": {"input_tokens": input_tokens, "output_tokens": 10},
    }


_CASE = EvalCase(
    id="q1", question="質問", expect_titles=("第3回.*宿題",), expect_answer=("docstring", "指示")
)


class TestGrade:
    def test_必要な語をすべて含み期待する資料を引用した回答は両方合格になる(self) -> None:
        result = grade(
            _CASE,
            _trace(
                answer="指示か docstring を変える",
                cited=["第3回_宿題資料"],
                returned=[("第3回_宿題資料", True)],
            ),
        )

        assert (result.retrieved, result.answer_ok, result.cited) == (True, True, True)

    def test_必要な語が1つでも欠ければ回答は不合格になる(self) -> None:
        result = grade(
            _CASE,
            _trace(answer="指示を変える", cited=["第3回_宿題資料"], returned=[]),
        )

        assert result.answer_ok is False

    def test_期待する資料が非表示でしか返っていなければ検索は不合格になる(self) -> None:
        result = grade(
            _CASE,
            _trace(answer="", cited=[], returned=[("第3回_宿題の文字起こし", False)]),
        )

        assert result.retrieved is False

    def test_回答が返らなかった質問はすべて不合格として数える(self) -> None:
        result = grade(_CASE, None)

        assert result.answered is False
        assert (result.retrieved, result.answer_ok, result.cited) == (False, False, False)

    def test_期待する資料を決めていない質問は検索と引用を採点しない(self) -> None:
        case = EvalCase(id="q2", question="一般", expect_titles=(), expect_answer=("sorted",))

        result = grade(case, _trace(answer="sorted を使う", cited=[], returned=[]))

        assert (result.retrieved, result.cited) == (None, None)


class TestSummarize:
    def test_回答なしは件数に出し秒数とトークンは回答が返った質問だけで集計する(self) -> None:
        answered = _trace(
            answer="指示と docstring",
            cited=["第3回_宿題資料"],
            returned=[("第3回_宿題資料", True)],
        )

        summary = summarize([grade(_CASE, answered), grade(_CASE, None)])

        assert summary["questions"] == 2
        assert summary["unanswered"] == 1
        assert summary["answer_ok"] == "1/2"
        assert summary["cited"] == "1/2"
        assert summary["input_tokens_mean"] == 100
        assert summary["elapsed_s_median"] == 2.0


class TestLoadCases:
    def test_JSONLの質問を読み込む(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            json.dumps(
                {"id": "q1", "question": "質問", "expect_titles": ["A"], "expect_answer": ["B"]},
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        assert load_cases(path) == [
            EvalCase(id="q1", question="質問", expect_titles=("A",), expect_answer=("B",))
        ]

    def test_同じidが2回出たらエラーになる(self, tmp_path: Path) -> None:
        line = json.dumps(
            {"id": "q1", "question": "質問", "expect_titles": [], "expect_answer": []}
        )
        path = tmp_path / "cases.jsonl"
        path.write_text(f"{line}\n{line}\n", encoding="utf-8")

        with pytest.raises(ValueError, match="q1"):
            load_cases(path)
