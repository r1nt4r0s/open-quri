# open-quri

学習支援サービス Quri の一部を、オープンソースとして公開するリポジトリです。AI × 教育の実験的なアイディアを、誰でも手元で試せる状態にすることを目指します。

ライセンスは [Apache License 2.0](LICENSE) です。

## 最終課題での取り組み

### 1. 選んだテーマと内容

テーマは **RAG の最適化** です。受講生が「第3回の宿題の実装では何を作りますか？」と尋ねたとき、目当ての回の教材を見つけ、
引用を付けて答えられるようにしました。

元の実装に講座の教材を読ませて質問を採点したところ、失敗の多くは回答の書き方ではなく検索にありました。教材の本文には
「第3回」と書かれていないことが多く、本文だけを探すと、別の回の振り返りや、引用に出せない非表示の教材が上位を占めます。
そこで、プロンプトやモデルではなく検索の並べ方を直しました。

### 2. 改善・追加した機能

| 機能 | 内容 |
|------|------|
| キーワード検索の並べ方 | 資料名とも照合し、珍しい語が一致した教材ほど上に並べる |
| ベクトル検索の並べ方 | 質問と資料名の「第N回」が一致した教材を優先し、同じブロックの重複を 1 件にまとめる |
| 非表示の教材の扱い | 表示できる教材が足りているときは、非表示の教材を 1 件までにする |
| 応答キャッシュ | 同じ質問に、LLM を呼ばず前の回答を返す（既定は無効）。引用の付かなかった回答と、会話の続きの質問は対象外 |
| Amazon Bedrock 対応 | 回答は Nova などのモデル、埋め込みは Titan Text Embeddings V2 で動かせる |
| Nova の癖への対処 | 本文に混ざる思考（`<thinking>`）を除き、根拠の申告を忘れたときは申告だけを取り直して引用を出す |
| 同時検索の不具合の修正 | モデルが検索を 2 つ同時に呼ぶと、回答が失敗することがあった |
| 評価と費用の試算 | 同じ質問で変更の前後を採点する `eval_rag.py` と、測ったトークン数から費用を出す `estimate_cost.py` |

#### 効果

26 問を変更の前後で 2 周ずつ、のべ 52 回ずつ答えさせて比べました。採点は LLM を使わず、必要な語と引用の有無だけで決めています。
Amazon Bedrock の Nova Lite（埋め込みは Titan Text Embeddings V2）と、Gemini（`gemini-3.5-flash-lite`、埋め込みは
`gemini-embedding-001`）の両方で測りました。

| 指標（2 周の合計） | Nova Lite 変更前 | Nova Lite 変更後 | Gemini 変更前 | Gemini 変更後 |
|------|------|------|------|------|
| 必要な語がそろった回答 | 36 / 52 | 49 / 52 | 47 / 52 | 52 / 52 |
| 期待した資料が検索で見つかった | 39 / 50 | 47 / 50 | 45 / 50 | 50 / 50 |
| 期待した資料を引用した | 36 / 50 | 46 / 50 | 43 / 50 | 49 / 50 |
| 1 問あたりの検索回数（平均） | 1.0 | 1.0 | 1.8 | 1.2 |
| 1 問あたりの入力トークン（平均） | 9,596 | 9,189（4% 減） | 13,741 | 8,121（41% 減） |
| 応答時間の中央値（1 周目 / 2 周目） | 4.1 秒 / 4.2 秒 | 4.3 秒 / 3.9 秒 | 3.1 秒 / 4.5 秒 | 5.3 秒 / 4.3 秒 |

- 検索の並べ方は、どちらのモデルでも回答と引用を良くしました
- 入力トークンが大きく減ったのは Gemini だけです。Gemini は見つかるまで検索をくり返すため、1 回で見つかると減ります。
  Nova Lite は変更前からほぼ 1 回しか検索しないので、減る分がありません
- 100 万問あたりの LLM の費用は、Nova Lite の実測のトークン数と単価（100 万トークンあたり入力 0.06 ドル・出力 0.24 ドル、
  2026 年 12 月、us-east-1）で約 692 ドルから約 668 ドルです。費用の面の効果は小さいといえます
- 応答時間は、どちらのモデルでも改善したとはいえません。大半は LLM の待ち時間です
- Nova Micro は Nova Lite より速く安い（中央値 2.9〜3.0 秒、100 万問で約 418 ドル。単価は料金表のカスタムモデル向けの行の値）ものの、必要な語がそろった回答は
  変更後でも 40 / 52 でした。教材の質問に答えさせるなら Nova Lite を勧めます
- 応答キャッシュを有効にすると、画面で同じ質問を送ったときの表示が 5.0 秒から 0.2 秒になりました（Gemini で 1 回の実測）

調整に使っていない質問での結果:

上の 26 問は、調整中に結果を見ています。そこで、期待する語と資料を実行前に固定した別の 32 問を用意し、Nova Lite で前後を 2 周ずつ
測りました。下の表は、教材に答えのない 4 問を除く 28 問の合計です。

| 指標（2 周の合計） | 変更前 | 変更後 |
|------|------|------|
| 必要な語がそろった回答 | 33 / 56 | 44 / 56 |
| 期待した資料が検索で見つかった | 38 / 56 | 52 / 56 |
| 期待した資料を引用した | 31 / 56 | 50 / 56 |

- 初めて見る質問でも良くなりましたが、正しい回答は 79% で、目標の 95% には届いていません。28 問では、前後の差を統計的に
  言い切れません（回答の正否を対にした検定で、1 周目 p = 0.18、2 周目 p = 0.07）
- 変更後の誤答 12 回のうち、4 回は資料が見つからず、8 回は資料が届いても答えを外しました。「4回目の宿題」のような書き方は、
  まだ回の番号として読み取れません
- 教材に答えのない 4 問には、変更の前後とも、断定せずに答えました
- キーワード検索の対策を 1 つずつ試すと、効果のほとんどは資料名との照合によるものでした（28 問中 18 問から 24 問）。珍しい語の重視と
  非表示の教材の制限は、資料名との照合に足しても、見つかる資料を増やしていません
- Gemini では、この 32 問を測っていません

結果を読むときの注意:

- Nova の変更前には、Nova の癖への対処と同時検索の修正も入れてあります。検索の並べ方だけの効果を比べるためです
- Nova への指示は、同じ 26 問の結果を見ながら 2 回直し、固定してから 2 周測りました。確認用に分けた 12 問も、
  調整中に結果を見ています
- 採点は語の一致によるもので、余分な誤りや分かりやすさは測れません。人による採点もしていません
- 教材索引は、講座の教材のテキストから自分で作ったものです（348 ブロック）
- ベクトル検索だけを 25 問で比べると、Gemini の埋め込みでは 20 問から 24 問に増えましたが、Titan では 21 問から 22 問でした

### 3. 起動手順

[起動](#起動)の手順のままで動きます。既存の設定や教材索引も、そのまま使えます。変更点は次の 2 つです。

- **Amazon Bedrock で動かす場合**: 設定を変え、教材索引を Titan の埋め込みで作り直します。手順は
  [`apps/demo-api/README.md` の「Amazon Bedrock で動かす」](apps/demo-api/README.md#amazon-bedrock-で動かす)にあります
- **応答キャッシュを使う場合**: `apps/demo-api/.env` に `RESPONSE_CACHE_MAX_ENTRIES=1000` のように残す件数を書きます

同じ評価を試すには、質問のファイルを用意して次を実行します（ファイルの書き方は `eval_rag.py` の先頭にあります）。

```bash
cd apps/demo-api
uv run python scripts/eval_rag.py --cases data/evals/cases.jsonl --out data/evals/after
```

### 4. 元の open-quri からの主な変更点

画面（learning-app）は変えていません。チャットエンジン（chat-core）に足した機能は、Nova を使うときだけ有効になります
（トレースに残す回答の修正だけは、どのモデルにも効きます）。

| ファイル | 変更 |
|------|------|
| `apps/demo-api/src/infrastructure/retrieval/sqlite_retriever.py` | 検索の並べ方、同時検索の修正 |
| `apps/demo-api/src/infrastructure/response_cache.py` | 応答キャッシュ（新規） |
| `apps/demo-api/src/infrastructure/llm_provider.py`、`embeddings.py` | Bedrock 対応、Nova 向けの設定 |
| `packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py` | 思考のタグの除去、根拠の取り直し、トレースに残す回答の修正 |
| `apps/demo-api/scripts/eval_rag.py`、`scripts/estimate_cost.py` | 評価と費用の試算（新規） |

直接の依存に [boto3](https://github.com/boto/boto3)（Apache License 2.0）を足しました。あわせて入る botocore と s3transfer も
Apache License 2.0、jmespath は MIT License、python-dateutil は BSD 3-Clause License です。

### 5. 特に評価してほしいポイント

- **失敗の原因を分けてから直したこと**: 検索・回答・引用を別々に採点し、検索の失敗だと確かめてから、検索だけを直しました
- **作り直しなしで効くこと**: 検索のときの並べ方だけを変えたので、いまある教材索引のままで効果が出ます
- **効かなかった結果も残したこと**: Nova では費用がほとんど下がらなかったこと、応答時間が改善しなかったこと、評価の限界も上に書きました

## いま動かせるもの

1. **モックモード**: 受講者向け SPA **learning-app** を MSW のモックだけで単体起動。バックエンド・LLM の API キー・認証（Auth0）はいずれも不要
2. **RAG agent モード**: 単体で動く RAG agent（`apps/demo-api`）に learning-app を接続し、教材のローカル検索つきチャットを体験。必要なのは各自の OpenAI API キー、Gemini API キー（Google AI Studio の無料枠でよい）、AWS の認証情報（Amazon Bedrock）のどれか 1 つのみ

```
apps/
  learning-app/     # 受講者向け React SPA
  demo-api/         # 単体で動く RAG agent（FastAPI + sqlite ローカル検索）
  desktop/          # デスクトップアプリの試作（検証用。製品のコードではない）
packages/
  ui/                          # @quri/ui            共有 UI コンポーネント
  material-viewer/             # @quri/material-viewer 教材ビューア（PDF / ipynb）
  auth-react/                  # @quri/auth-react    ログイン（useAuth()。Auth0 / 汎用 OIDC）
  contracts/                   # @quri/contracts     受講者向け API 契約
  eslint-config/               # @quri/eslint-config ESLint の共通設定
  chat-core/                   # quri-chat-core      chat ドメイン + RAG チャットエンジン（Python）
  chat-presentation-adapters/  # quri-chat-presentation-adapters chat のイベントを SSE の形式に変換する（Python）
  primitives/                  # quri-primitives     ドメインの基本型（Python）
  ruff-config/                 # quri-ruff-config    ruff の共通設定（Python）
  ast-grep-rules/              # quri-ast-grep-rules ESLint と ruff にない自作の lint ルール（ast-grep・Python）
```

## 必要なもの

- Node.js 24（`.nvmrc` 参照）
- pnpm 10（`packageManager` でピン留め済み）
- （demo-api モードのみ）[uv](https://docs.astral.sh/uv/) 0.12.10 以降と、OpenAI API キー・Gemini API キー・AWS の認証情報（Amazon Bedrock）のどれか

## 起動

```bash
pnpm install
pnpm dev            # http://localhost:5173
```

`pnpm dev` は demo-api の前提（uv / `LLM_PROVIDER` に対応する API キー / ANSWER_AGENT_MODEL_NAME / 教材索引）が揃っていれば **demo-api + learning-app を同時起動**し、揃っていなければ案内を表示して **MSW モックモード**で起動します。設定は demo-api 自身の設定の読み込みで確かめるので、`apps/demo-api/.env` はサーバと同じ書き方（行末コメントなど）で読まれます。モックモードを明示するには `pnpm dev:mock` を使います。

demo-api モードのセットアップ（環境変数・教材索引の作り方・教材の差し替え）は [`apps/demo-api/README.md`](apps/demo-api/README.md) を参照してください。

### Gemini（無料枠）で動かす

OpenAI のキーがなくても、Google AI Studio の無料枠の Gemini API キーだけで demo-api モードを動かせます。
`apps/demo-api/.env` に次を書き、Gemini の埋め込みで作った教材索引を `apps/demo-api/data/index.sqlite` に置いてから
`pnpm dev` を実行します。

```bash
# apps/demo-api/.env
LLM_PROVIDER=gemini
GEMINI_API_KEY=...                            # 環境変数で渡しているなら書かなくてよい
ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite
```

1 つの質問で Gemini を複数回呼ぶため、無料枠の 1 分あたりの上限にすぐ達します。チャットに
「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」と出たら、1 分ほど待ってから送り直してください。
索引の作り方と、上限に達したときの詳しい対処は [`apps/demo-api/README.md` の「Gemini（無料枠）で動かす」](apps/demo-api/README.md#gemini無料枠で動かす)を参照してください。

> [!NOTE]
> 教材は同梱していません。`apps/demo-api/README.md` の手順で索引（`index.sqlite`）を生成するか、
> 配布された `index.sqlite` と教材ファイルを受け取った場合は `apps/demo-api/README.md` の
> 「配布された教材索引（index.sqlite）を使う」に従って配置してください。

`pnpm dev` で起動した demo-api は、`apps/demo-api/src` と `packages/chat-core/src` のファイルを保存すると自動で再起動します（数秒）。

## GitHub Codespaces で動かす

手元に Node.js・pnpm・uv を入れずに、ブラウザだけで demo-api と learning-app を動かせます。Codespace を作ると、`.devcontainer/` の設定で Node.js 24・pnpm 10・uv と依存が入ります。

Codespace を作ってから最初の質問を送るまで、**約 5 分** かかります（2-core のマシン、プリビルドなしで実測）。

| 区間 | 時間 |
|------|------|
| 作成から、ブラウザで VS Code が開くまで | 約 2 分 |
| 教材索引を置いて展開するまで | 約 1 分 |
| `pnpm dev` を実行してから、ブラウザで learning-app が開けるまで | 約 2 分 |

実測には `.md` 1 件の小さな教材索引を使いました。配布される索引や教材ファイルが大きいときは、アップロードの分だけ長くなります。

### 1. API キーを Codespaces のシークレットに登録する

API キーはコードやファイルに書かず、Codespaces のシークレットとして渡します。Codespace を作る **前に** 登録してください（作った後に登録したときは、Codespace の停止と再開が要ります）。

1. GitHub の [Settings → Codespaces](https://github.com/settings/codespaces) の「Secrets」で「New secret」を押す
2. 次の 2 つを登録し、それぞれ「Repository access」でこのリポジトリを選ぶ

| 名前 | 値 |
|------|-----|
| `OPENAI_API_KEY` | OpenAI API キー |
| `ANSWER_AGENT_MODEL_NAME` | 応答に使うモデル名。動作を確かめたのは `gpt-5.4` |

リポジトリの「Code → Codespaces → … → New with options」から作る場合は、作成画面の「Recommended secrets」でも入力できます。

### 2. Codespace を作る

リポジトリの「Code → Codespaces → Create codespace on main」を押します。ブラウザに VS Code が開き、続けて依存のインストールが走ります。ターミナルにプロンプトが戻るまで待ってください。

### 3. 教材索引と教材ファイルを置く

配布された `data/` ディレクトリを、左のエクスプローラーの `apps/demo-api/` にドラッグ＆ドロップします。置き終えると次の形になります（`apps/demo-api/data/` は `.gitignore` 済みで、コミットされません）。

```
apps/demo-api/data/
├── index.sqlite
└── materials/
```

zip で配られた場合は、zip を `apps/demo-api/` にドロップしてから、ターミナルで展開します。

```bash
cd apps/demo-api && python -m zipfile -e data.zip . && cd -
```

### 4. 起動する

```bash
pnpm dev
```

`learning-app は https://<codespace 名>-5173.app.github.dev で開きます` と表示され、ブラウザの新しいタブで learning-app が開きます。開かないときは、下のパネルの「ポート」タブで 5173 の地球儀のアイコンを押します。

- ブラウザが開くのは learning-app（5173）だけです。API と教材ファイルは learning-app の dev サーバーが demo-api（8001）へ中継するので、どちらのポートも「プライベート」のままで動きます。公開に変える必要はありません
- この中継は、ブラウザで開いた Codespace で使う前提です。VS Code のデスクトップ版から Codespace につないだ場合は動きません

### 5. システムプロンプトを書き換える

システムプロンプトは `pydantic_ai_engine.py` の `_ANSWER_RULES` です。`pnpm dev` を動かしているのとは別のターミナルで、次のコマンドを実行するとエディターで開きます（ターミナルは、パネルの「＋」で増やせます）。

```bash
code packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py
```

`_ANSWER_RULES = (` の下に、1 行ずつ `"...\n"` の形で指示が並んでいます。たとえば 1 行目の下に次の 1 行を足すと、回答の最後に確認の問題がつくようになります。

```python
_ANSWER_RULES = (
    "You are an educational assistant. Answer students' questions carefully.\n"
    "Always end your answer with one short quiz question to check the student's understanding.\n"
    ...
```

保存すると demo-api が自動で再起動し（ターミナルに `Reloading...` と出ます）、次の質問から新しいプロンプトで答えます。learning-app の再読み込みや `pnpm dev` のやり直しは要りません。

### 6. 回答までの流れ（トレース）を読む

Codespaces では `QURI_TRACE=1` にしてあり、質問を送るたびに、`pnpm dev` のターミナルに `--- trace ---` から `--- end trace ---` までのまとまりが出ます。AI が呼んだ検索のツールと返ったチャンク、AI が根拠として申告したチャンクと、アプリが引用から外したチャンクとその理由が読めます。

同じ中身は `apps/demo-api/data/traces.jsonl` に 1 回の質問につき 1 行で残ります。システムプロンプトを書き換えると `[versions]` の `prompt=` の値が変わるので、書き換えの前後の回答を見比べられます。読み方と `jq` での集計の例は [`apps/demo-api/README.md`](apps/demo-api/README.md) の「トレースを読む」を参照してください。

### うまくいかないとき

| 症状 | 対処 |
|------|------|
| `pnpm dev` が「MSW モックモードで起動します」と表示する | 表示された不足を解消して `pnpm dev` をやり直す。シークレットを Codespace を作った後に登録したときは、Codespace を停止して再開する。急ぐときは `apps/demo-api/.env` に `OPENAI_API_KEY=...` と `ANSWER_AGENT_MODEL_NAME=...` を書いてもよい（`.gitignore` 済み） |
| `Port 5173 is already in use` で止まる | 前の `pnpm dev` が残っている。そのターミナルが残っていれば Ctrl+C で止める。見つからなければ、下の「残った `pnpm dev` を止める」の手順で止めてからやり直す |
| 質問を送るとエラーになる | ターミナルの demo-api のログを見る。API キーの誤りやモデル名の誤りが多い。モデルによっては動かないことがあるので、まず `ANSWER_AGENT_MODEL_NAME` を `gpt-5.4` にして試す |
| 教材を開くと 404 になる | `apps/demo-api/data/materials/` のファイル名が索引と一致しているか確かめる（[`apps/demo-api/README.md`](apps/demo-api/README.md) を参照） |
| 「教材索引のスキーマバージョンが一致しません」で起動しない | このリポジトリの版に合う `index.sqlite` を配布元から取り直す |

#### 残った `pnpm dev` を止める

learning-app（5173）と demo-api（8001）で待っているプロセスを探し、その pid を止めます（`pkill -f "vite --port 5173"` では、プロセスのコマンド名が一致せず止まりません）。

```bash
ss -ltnp | grep -E ':(5173|8001) '
# LISTEN ... 127.0.0.1:5173 ... users:(("node",pid=1234,fd=23))
kill 1234   # 表示された pid に置き換える
```

## 動作確認用のサンプル教材（モックモード）

MSW モックモードで教材ビューア（PDF / Jupyter Notebook）を手元で確認するには、**任意の** PDF / ipynb を以下の名前で配置してください。モックハンドラがこれらを教材の中身として参照します。

| 配置先 | 用途 |
|--------|------|
| `apps/learning-app/public/sample_portrait.pdf` | 縦向きの PDF 教材 |
| `apps/learning-app/public/sample_landscape.pdf` | 横向きの PDF 教材（講義スライド等） |
| `apps/learning-app/public/sample_notebook.ipynb` | 演習ノートブック |

権利保護のためサンプル教材はリポジトリに同梱していません。これらのパスは `.gitignore` で除外済みなので、配置したファイルがコミットされることはありません。未配置の場合は教材ビューアがファイルを読み込めず 404 になりますが、それ以外の機能は問題なく動作します。

## テスト / Lint

```bash
pnpm test           # 各ワークスペースの単体テスト
pnpm lint           # TypeScript の各パッケージの ESLint
pnpm format         # Prettier
```

Python のパッケージ（`packages/` と `apps/` の下で `pyproject.toml` を持つもの）は、ルートの `pyproject.toml` で 1 つの [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) にまとめ、外部の依存の版を ルートの `uv.lock` 1 つで固定しています。テストと lint は、パッケージのディレクトリで流します。

```bash
cd packages/chat-core
uv sync --all-extras   # このパッケージとそれが使う依存だけを、ルートの .venv に入れる
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

- `.venv` はルートの 1 つを共有します。別のパッケージのディレクトリで `uv sync` すると、そのパッケージの依存に入れ替わります。すべてのパッケージの依存を入れるには、ルートで `uv sync --all-packages --all-extras` を流します
- 依存を足したり上げたりしたら、`uv lock` でルートの `uv.lock` を更新します。パッケージ間の依存は `tool.uv.sources` の `workspace = true` で指します

ESLint と ruff にない自作のルール（Python の複数行コメントの禁止など）は、PR で追加した行だけを検査します。使い方は [`packages/ast-grep-rules/README.md`](packages/ast-grep-rules/README.md) を参照してください。

## 貢献・脆弱性の報告

- 現在、メンテナー以外からの Pull Request は受け付けていません。提案やバグ報告は Issue で受け付けています。詳しくは [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。
- 脆弱性は公開の Issue には書かず、[SECURITY.md](SECURITY.md) の手順で非公開で報告してください。

## 開発上の注意

- このリポジトリは一般公開されています。**秘密情報（API キー・トークン・本番のホスト名やバケット名など）は一切コミットしないでください。**
- API 契約は受講者向けの必要最小限のみを公開します。非公開エンドポイントの形状を持ち込まないでください。
- 教材のドキュメント（多言語教材）の契約の意味は [多言語教材の公開契約](docs/multilingual-materials-contract.md) を参照してください。
- Claude Code / Codex の共通設定を変更する場合は、[AI agent 設定の SSOT](docs/agent-configuration.md)を参照してください。

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。著作権表示は [NOTICE](NOTICE) を参照してください。
