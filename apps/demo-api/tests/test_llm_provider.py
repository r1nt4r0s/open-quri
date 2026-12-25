"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立てのテスト"""

import pytest
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings
from src.infrastructure.embeddings import BedrockEmbedder, GeminiEmbedder, OpenAIEmbedder
from src.infrastructure.llm_provider import (
    NOVA_INSTRUCTIONS,
    answer_style,
    create_llm_provider,
    ensure_llm_credentials,
)


class TestCreateLlmProvider:
    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="gemini", gemini_api_key="gemini-fake")
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)

    def test_BedrockではBedrockのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(AgentSettings(llm_provider="bedrock"))

        model = provider.create_chat_model("us.amazon.nova-lite-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "us.amazon.nova-lite-v1:0"
        assert isinstance(provider.create_embedder(), BedrockEmbedder)

    def test_BedrockはAWS_REGIONで指定したリージョンを呼ぶ(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="bedrock", aws_region="ap-northeast-1")
        )

        model = provider.create_chat_model("apac.amazon.nova-lite-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.client.meta.region_name == "ap-northeast-1"

    @pytest.mark.parametrize(
        ("model_name", "temperature"),
        [("us.amazon.nova-lite-v1:0", 0.0), ("us.anthropic.claude-haiku-4-5-20251001-v1:0", None)],
    )
    def test_Novaだけツールの引数を崩さないよう温度を0にする(
        self, model_name: str, temperature: float | None
    ) -> None:
        provider = create_llm_provider(AgentSettings(llm_provider="bedrock"))

        settings = provider.create_chat_model(model_name).settings or {}

        assert settings.get("temperature") == temperature


class TestAnswerStyle:
    def test_Novaでは思考のタグを除き答え方の指示と根拠の取り直しを足す(self) -> None:
        assert answer_style("us.amazon.nova-micro-v1:0") == {
            "thinking_tags": ("<thinking>", "</thinking>"),
            "extra_instructions": NOVA_INSTRUCTIONS,
            "ask_missing_basis": True,
        }

    @pytest.mark.parametrize("model_name", ["gpt-5.4", "gemini-3.5-flash-lite"])
    def test_ほかのモデルでは何も変えない(self, model_name: str) -> None:
        assert answer_style(model_name) == {}


class TestEnsureLlmCredentials:
    @pytest.fixture(autouse=True)
    def _no_aws_credentials(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        """開発者の AWS の設定と、EC2 などのメタデータの認証情報を読まないようにする"""
        for name in (
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
            "AWS_BEARER_TOKEN_BEDROCK",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    def test_BedrockでAWSの認証情報がなければログイン方法を案内するエラーになる(self) -> None:
        with pytest.raises(RuntimeError) as exc_info:
            ensure_llm_credentials(AgentSettings(llm_provider="bedrock"))

        assert "LLM_PROVIDER=bedrock" in str(exc_info.value)
        assert "aws sso login" in str(exc_info.value)

    @pytest.mark.parametrize(
        "env",
        [
            {"AWS_ACCESS_KEY_ID": "fake", "AWS_SECRET_ACCESS_KEY": "fake"},
            {"AWS_BEARER_TOKEN_BEDROCK": "fake"},
        ],
        ids=["アクセスキー", "BedrockのAPIキー"],
    )
    def test_BedrockはAWSの認証情報があればAPIキーの設定なしで通る(
        self, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name, value in env.items():
            monkeypatch.setenv(name, value)

        ensure_llm_credentials(AgentSettings(llm_provider="bedrock"))  # 例外なし
