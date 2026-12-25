"""コスト試算スクリプト（scripts/estimate_cost.py）のテスト"""

import json
from pathlib import Path

import pytest

from scripts.estimate_cost import Prices, estimate, main

_PRICES = Prices(input_per_million=1.0, output_per_million=4.0)


def test_1問あたりの費用は入力と出力のトークン数に単価を掛けた合計になる() -> None:
    result = estimate(input_tokens=10_000, output_tokens=500, prices=_PRICES, questions=1)

    assert result.per_question_usd == pytest.approx(0.012)


def test_総額は質問の数に比例する() -> None:
    result = estimate(input_tokens=10_000, output_tokens=500, prices=_PRICES, questions=1000)

    assert result.total_usd == pytest.approx(12.0)


def test_前の回答を返した質問には費用がかからない() -> None:
    result = estimate(
        input_tokens=10_000, output_tokens=500, prices=_PRICES, questions=1000, cache_hit_rate=0.25
    )

    assert result.total_usd == pytest.approx(9.0)
    assert result.per_question_usd == pytest.approx(0.009)


@pytest.mark.parametrize("rate", [-0.1, 1.1])
def test_割合が0から1の外ならエラーになる(rate: float) -> None:
    with pytest.raises(ValueError, match="0 から 1"):
        estimate(input_tokens=1, output_tokens=1, prices=_PRICES, questions=1, cache_hit_rate=rate)


def test_評価の結果から平均トークン数を読んで試算する(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps({"summary": {"input_tokens_mean": 10_000, "output_tokens_mean": 500}}),
        encoding="utf-8",
    )

    main(
        ["--report", str(report), "--questions", "1000"]
        + ["--input-price", "1.0", "--output-price", "4.0"]
    )

    assert json.loads(capsys.readouterr().out) == {"per_question_usd": 0.012, "total_usd": 12.0}
