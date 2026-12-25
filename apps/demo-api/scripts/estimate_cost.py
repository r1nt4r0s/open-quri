"""評価で測ったトークン数から、LLM の費用を試算する CLI

使い方（apps/demo-api から。単価は 100 万トークンあたりの米ドルで、使うモデルの最新の値を渡す）:

    uv run python scripts/estimate_cost.py --report data/evals/after/report.json \
        --questions 100000 --input-price 0.06 --output-price 0.24

単価は変わるため、スクリプトには持たせない。質問の埋め込み・サーバ・通信の費用は含まない。
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Prices:
    """100 万トークンあたりの単価（米ドル）"""

    input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class CostEstimate:
    per_question_usd: float
    total_usd: float


def estimate(
    *,
    input_tokens: float,
    output_tokens: float,
    prices: Prices,
    questions: int,
    cache_hit_rate: float = 0.0,
) -> CostEstimate:
    """平均トークン数と質問の数から費用を試算する。

    Args:
        cache_hit_rate: 前の回答をそのまま返せる質問の割合（0 から 1）。その分の LLM の費用は 0

    Raises:
        ValueError: cache_hit_rate が 0 から 1 の外
    """
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError(f"cache_hit_rate は 0 から 1 で指定してください: {cache_hit_rate}")
    generated = (
        input_tokens * prices.input_per_million + output_tokens * prices.output_per_million
    ) / 1_000_000
    per_question = generated * (1.0 - cache_hit_rate)
    return CostEstimate(per_question_usd=per_question, total_usd=per_question * questions)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="評価の結果から LLM の費用を試算する")
    parser.add_argument(
        "--report", type=Path, required=True, help="eval_rag.py が書いた report.json"
    )
    parser.add_argument("--questions", type=int, required=True, help="試算する質問の数")
    parser.add_argument("--input-price", type=float, required=True, help="入力の単価")
    parser.add_argument("--output-price", type=float, required=True, help="出力の単価")
    parser.add_argument(
        "--cache-hit-rate", type=float, default=0.0, help="前の回答を返せる質問の割合（0 から 1）"
    )
    args = parser.parse_args(argv)
    summary = json.loads(args.report.read_text(encoding="utf-8"))["summary"]
    result = estimate(
        input_tokens=summary["input_tokens_mean"],
        output_tokens=summary["output_tokens_mean"],
        prices=Prices(input_per_million=args.input_price, output_per_million=args.output_price),
        questions=args.questions,
        cache_hit_rate=args.cache_hit_rate,
    )
    print(json.dumps({k: round(v, 6) for k, v in asdict(result).items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
