"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings

# API キーを設定で受け取る提供元
ApiKeyProviderName = Literal["openai", "gemini"]
# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う。
# bedrock は AWS の標準の認証情報（aws sso login など）を使い、キーを設定に持たない
LlmProviderName = ApiKeyProviderName | Literal["bedrock"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    aws_region: str = "us-east-1"
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"
    # 同じ質問に前の回答を返すために残す件数。0 なら残さず、毎回 LLM に答えさせる
    response_cache_max_entries: int = Field(default=0, ge=0)

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_api_key(self, provider: ApiKeyProviderName) -> str:
        """provider の API キーを返す。

        Raises:
            RuntimeError: そのキーが未設定の場合（設定方法を案内する）
        """
        match provider:
            case "openai":
                api_key, env_name, placeholder = self.openai_api_key, "OPENAI_API_KEY", "openai"
            case "gemini":
                api_key, env_name, placeholder = self.gemini_api_key, "GEMINI_API_KEY", "gemini"
        if not api_key:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key
