"""LLM_PROVIDER ごとの、チャット応答のモデルと質問の埋め込みの組み立て

チャット応答と埋め込みは同じ提供元の API キー（Bedrock は AWS の認証情報）1 つで動かす。Gemini は、講座の演習で
受講生が Google AI Studio の無料枠のキーだけで demo-api を動かせるようにするためのもの。
"""

import os
from typing import Any, Protocol, TypedDict

import boto3
from google import genai
from pydantic_ai.models import Model
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.settings import ModelSettings
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials, build_async_openai_client

from src.config import AgentSettings
from src.infrastructure.embeddings import (
    BedrockEmbedder,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)

# Nova は、検索せずに答える、日本語の質問を英語に訳して検索や回答をする、申告の JSON を本文に書く、
# 根拠の申告の後に「記録しました」とだけ書く、という崩れ方をする
NOVA_INSTRUCTIONS = (
    "Follow these steps for every question:\n"
    "1. Call a search tool first, even when the question is about schedules, deadlines, rules or "
    "commands. Write search keywords in the language of the user's message, and keep lecture "
    "numbers exactly as written (e.g. 第3回). Never translate them.\n"
    "2. Call record_answer_basis as a tool call before writing any answer, with the block_id "
    "values copied exactly from the search results. Never write its name, arguments or JSON in "
    "the response text.\n"
    "3. After that tool returns, write the complete answer to the user's question, including the "
    "commands, file names, settings and numbers found in the materials. Never reply only that the "
    "basis was recorded, and never mention the tools.\n"
    "Write the answer in the language of the user's message: a Japanese question always gets a "
    "Japanese answer. Use plain Markdown without wrapping it in XML tags."
)


class AnswerStyle(TypedDict, total=False):
    """モデルの癖に合わせて PydanticAIChatEngine に足す引数"""

    thinking_tags: tuple[str, str]
    extra_instructions: str
    ask_missing_basis: bool


def _is_nova(model_name: str) -> bool:
    return "amazon.nova-" in model_name


def answer_style(model_name: str) -> AnswerStyle:
    """モデルの癖に合わせた引数を返す。癖のないモデルでは空を返す"""
    if not _is_nova(model_name):
        return {}
    return {
        "thinking_tags": ("<thinking>", "</thinking>"),
        "extra_instructions": NOVA_INSTRUCTIONS,
        "ask_missing_basis": True,
    }


class LlmProvider(Protocol):
    """チャット応答のモデルと質問の埋め込みを、同じ提供元から作る"""

    def create_chat_model(self, model_name: str) -> Model:
        """ANSWER_AGENT_MODEL_NAME のモデルを作る"""
        ...

    def create_embedder(self) -> Embedder:
        """検索と索引づくりに使う埋め込みを作る"""
        ...


class OpenAILlmProvider:
    """OpenAI API で応答と埋め込みを作る"""

    def __init__(self, api_key: str):
        self._creds = OpenAICredentials(api_key=api_key)

    def create_chat_model(self, model_name: str) -> Model:
        return create_openai_model(ModelPolicy(answer_agent_model_name=model_name), self._creds)

    def create_embedder(self) -> Embedder:
        return OpenAIEmbedder(client=build_async_openai_client(self._creds))


class GeminiLlmProvider:
    """Gemini API（Google AI Studio のキー）で応答と埋め込みを作る"""

    def __init__(self, client: genai.Client):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return GoogleModel(model_name, provider=GoogleProvider(client=self._client))

    def create_embedder(self) -> Embedder:
        return GeminiEmbedder(self._client)


class BedrockLlmProvider:
    """Amazon Bedrock で応答と埋め込みを作る"""

    def __init__(self, client: Any):
        """client は boto3 の bedrock-runtime クライアント（boto3 が型を提供しないため Any）"""
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return BedrockConverseModel(
            model_name,
            provider=BedrockProvider(bedrock_client=self._client),
            settings=ModelSettings(temperature=0.0) if _is_nova(model_name) else None,
        )

    def create_embedder(self) -> Embedder:
        return BedrockEmbedder(self._client)


def ensure_llm_credentials(settings: AgentSettings) -> None:
    """LLM_PROVIDER に対応する API キーか認証情報があることを確かめる。

    Raises:
        RuntimeError: 見つからない場合（設定方法を案内する）
    """
    if settings.llm_provider != "bedrock":
        settings.require_api_key(settings.llm_provider)
        return
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or boto3.Session().get_credentials():
        return
    raise RuntimeError(
        "AWS の認証情報が見つかりません（LLM_PROVIDER=bedrock）。\n"
        "`aws sso login` でログインし、環境変数 AWS_PROFILE にプロファイル名を設定してください。\n"
        "AWS の認証情報は .env からは読みません。"
    )


def create_llm_provider(settings: AgentSettings) -> LlmProvider:
    """LLM_PROVIDER に応じた LlmProvider を作る。

    Raises:
        RuntimeError: LLM_PROVIDER に対応する API キーが未設定の場合
    """
    match settings.llm_provider:
        case "openai":
            return OpenAILlmProvider(settings.require_api_key("openai"))
        case "gemini":
            return GeminiLlmProvider(genai.Client(api_key=settings.require_api_key("gemini")))
        case "bedrock":
            return BedrockLlmProvider(
                boto3.client("bedrock-runtime", region_name=settings.aws_region)
            )
