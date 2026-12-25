"""RAG の回答を、同じ質問で変更の前後に採点して比べる CLI

使い方（apps/demo-api から。LLM_PROVIDER などはサーバと同じく環境変数か .env から読む）:

    uv run python scripts/eval_rag.py --cases data/evals/cases.jsonl --out data/evals/before

質問は 1 行に 1 件の JSON で書く:

    {"id": "q1", "question": "…", "expect_titles": ["第3回.*宿題"], "expect_answer": ["docstring"]}

- expect_titles: 根拠になるはずの資料名（正規表現）。全部そろって合格。空なら検索と引用を採点しない
- expect_answer: 回答に必要な語（正規表現）。全部そろって合格

採点は LLM を使わず、語と引用の有無だけで決める。同じ回答なら必ず同じ結果になる。
エラーになった質問はトレースに残らないため、回答なし（unanswered）として別に数える。
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from httpx import ASGITransport, AsyncClient  # noqa: E402

from src.config import AgentSettings  # noqa: E402
from src.main import create_app  # noqa: E402


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    expect_titles: tuple[str, ...]
    expect_answer: tuple[str, ...]


@dataclass(frozen=True)
class EvalResult:
    """1 問の採点結果。retrieved と cited の None は、期待する資料がなく採点しないことを表す"""

    id: str
    answered: bool
    retrieved: bool | None
    answer_ok: bool
    cited: bool | None
    searches: int
    elapsed_s: float
    input_tokens: int
    output_tokens: int


def load_cases(path: Path) -> list[EvalCase]:
    """評価用の質問を読み込む。

    Raises:
        ValueError: 同じ id の質問がある
    """
    cases = [
        EvalCase(
            id=raw["id"],
            question=raw["question"],
            expect_titles=tuple(raw["expect_titles"]),
            expect_answer=tuple(raw["expect_answer"]),
        )
        for raw in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    ]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"id が重複しています: {case.id}")
        seen.add(case.id)
    return cases


def _all_match(patterns: Sequence[str], texts: Sequence[str]) -> bool:
    return all(any(re.search(p, text) for text in texts) for p in patterns)


def grade(case: EvalCase, trace: dict[str, Any] | None) -> EvalResult:
    """1 問を採点する。trace が None なら、回答が返らなかった質問として扱う"""
    has_expected_titles = bool(case.expect_titles)
    if trace is None:
        return EvalResult(
            id=case.id,
            answered=False,
            retrieved=False if has_expected_titles else None,
            answer_ok=False,
            cited=False if has_expected_titles else None,
            searches=0,
            elapsed_s=0.0,
            input_tokens=0,
            output_tokens=0,
        )
    # 非表示の資料は引用に出せないため、返っていても根拠が見つかったとは数えない
    returned = [r["title"] for c in trace["tool_calls"] for r in c["results"] if r["visible"]]
    cited = [c["title"] for c in trace["citations"]]
    return EvalResult(
        id=case.id,
        answered=True,
        retrieved=_all_match(case.expect_titles, returned) if has_expected_titles else None,
        answer_ok=_all_match(case.expect_answer, [trace["answer"]]),
        cited=_all_match(case.expect_titles, cited) if has_expected_titles else None,
        searches=len(trace["tool_calls"]),
        elapsed_s=trace["elapsed_s"],
        input_tokens=trace["usage"]["input_tokens"],
        output_tokens=trace["usage"]["output_tokens"],
    )


def _ratio(values: Sequence[bool | None]) -> str:
    graded = [v for v in values if v is not None]
    return f"{sum(graded)}/{len(graded)}"


def summarize(results: Sequence[EvalResult]) -> dict[str, Any]:
    """採点結果を集計する。秒数・トークン・検索回数は、回答が返った質問だけで計算する"""
    answered = [r for r in results if r.answered]
    summary: dict[str, Any] = {
        "questions": len(results),
        "unanswered": len(results) - len(answered),
        "retrieved": _ratio([r.retrieved for r in results]),
        "answer_ok": _ratio([r.answer_ok for r in results]),
        "cited": _ratio([r.cited for r in results]),
    }
    if answered:
        summary |= {
            "searches_mean": round(statistics.mean(r.searches for r in answered), 2),
            "elapsed_s_median": round(statistics.median(r.elapsed_s for r in answered), 2),
            "input_tokens_mean": round(statistics.mean(r.input_tokens for r in answered)),
            "output_tokens_mean": round(statistics.mean(r.output_tokens for r in answered)),
        }
    return summary


async def _ask(client: AsyncClient, question: str, trace_file: Path) -> dict[str, Any] | None:
    """新しいスレッドで質問し、増えたトレースを返す。エラーならトレースが増えず None を返す"""
    before = trace_file.read_text(encoding="utf-8") if trace_file.exists() else ""
    response = await client.post(
        "/v1/chat", json={"message": question, "request_token": str(uuid.uuid4())}
    )
    response.raise_for_status()
    added = trace_file.read_text(encoding="utf-8")[len(before) :] if trace_file.exists() else ""
    return json.loads(added) if added else None


async def _run(cases: Sequence[EvalCase], out: Path, interval_s: float, attempts: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    trace_file = out / "traces.jsonl"
    trace_file.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        settings = AgentSettings(
            quri_trace=True,
            quri_trace_file=str(trace_file),
            # 質問の履歴を、ふだん使う chat.sqlite に混ぜない
            chat_db_path=str(Path(tmp) / "chat.sqlite"),
            # 毎回作り直した回答を採点する
            response_cache_max_entries=0,
        )
        app = create_app(settings)
        results: list[EvalResult] = []
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost", timeout=None
        ) as client:
            for case in cases:
                trace = None
                for _ in range(attempts):
                    trace = await _ask(client, case.question, trace_file)
                    await asyncio.sleep(interval_s)
                    if trace is not None:
                        break
                results.append(grade(case, trace))
    report = {"summary": summarize(results), "results": [asdict(r) for r in results]}
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="評価用の質問に答えさせて採点する")
    parser.add_argument("--cases", type=Path, required=True, help="評価用の質問（JSONL）")
    parser.add_argument("--out", type=Path, required=True, help="トレースと採点結果の置き場所")
    parser.add_argument(
        "--interval-sec", type=float, default=0.0, help="質問の間隔（レート制限の対策）"
    )
    parser.add_argument(
        "--attempts", type=int, default=1, help="回答が返らないときに、送る回数の上限"
    )
    args = parser.parse_args(argv)
    asyncio.run(_run(load_cases(args.cases), args.out, args.interval_sec, args.attempts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
