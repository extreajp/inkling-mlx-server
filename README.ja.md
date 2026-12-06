# Inkling 2 Mini OpenAI 互換サーバー

ローカルの MLX Inkling 2 Mini モデルを包む薄い FastAPI ラッパー。OpenAI 互換の `/v1/chat/completions` エンドポイントを公開し、Inkling の特殊タグを `reasoning_content` / `content` / `tool_calls` に分離します。

## ファイル構成

- `inkling_openai_server.py` - FastAPI アプリ、モデル読み込み、タグパーサー、エンドポイント
- `serve.py` - uvicorn ランチャー
- `test_tag_parser.py` - パーサーの最小セルフチェック

## 必要環境

Inkling 2 Mini 対応の Python 環境（MLX + `transformers` / `mlx-lm` の Inkling モデルクラス）が必要です。依存関係をインストール:

```sh
python3 -m pip install -r requirements.txt
```

環境に Inkling 対応版がない場合は、互換性のある `mlx-lm` と `transformers` のバージョンを先にインストールしてください。

## 起動方法

Inkling 互換の依存が揃った環境で実行:

```sh
cd serve_inkling_openai
uv run --with fastapi --with uvicorn --with "git+https://github.com/jundot/mlx-lm@inkling2-mini" \
  python3 serve.py --host 0.0.0.0 --port 8080
```

依存がすでにアクティブな Python 環境にインストール済みなら、こちらでも動作します:

```sh
cd serve_inkling_openai
python3 serve.py --host 0.0.0.0 --port 8080
```

`serve.py` の引数:

- `--host` - バインドホスト（既定: `0.0.0.0`）
- `--port` - バインドポート（既定: `8080`）
- `--model-path` - Inkling モデルディレクトリのパス（環境変数 `INKLING_MODEL_PATH` より優先）

環境変数:

- `INKLING_MODEL_PATH` - モデルディレクトリ（既定: `../Models/Inkling-2-Mini`）
- `INKLING_MODEL_NAME` - 提供するモデル名（既定: `inkling-2-mini`）

## エンドポイント

- `GET /health` - ヘルスチェック（`{"status": "ok", "model": ...}`）
- `GET /v1/models` - モデル一覧（OpenAI 互換）
- `POST /v1/chat/completions` - チャット補完（`"stream": true` でストリーミング対応）

## API 例

非ストリーミングのリクエスト:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi in one word."}],"stream":false,"max_tokens":2048}'
```

レスポンス例（コード構造に基づく例。実機出力とは異なる場合があります）:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1700000000,
  "model": "inkling-2-mini",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hi",
        "reasoning_content": "..."
      },
      "finish_reason": "stop"
    }
  ]
}
```

ツールコールが発生した場合は `message.tool_calls` に OpenAI 形式の配列が入り、`finish_reason` は `"tool_calls"` になります:

```json
{
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "",
        "tool_calls": [
          {
            "index": 0,
            "id": "call_...",
            "type": "function",
            "function": {
              "name": "get_weather",
              "arguments": "{\"city\":\"Osaka\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ]
}
```

ストリーミングは `"stream": true` で有効化され、`text/event-stream` で SSE チャンクを返します。各チャンクの `choices[0].delta` に `reasoning_content` / `content` / `tool_calls` が段階的に含まれ、最後に `finish_reason` と `data: [DONE]` が出力されます。

## テスト

パーサーの最小セルフチェック:

```sh
cd serve_inkling_openai
python3 test_tag_parser.py
```

期待される出力:

```text
tag parser self-check: OK
```

## 注意事項

- `reasoning_effort` はリクエストボディで指定でき、チャットテンプレートに転送されます。
- `max_tokens` の既定値は `8192` です。
- 複数ターン応答を高速化するため、プロンプトの KV キャッシュ再利用が有効です。
- 初版はテキスト中心です。画像入力はピクセルとして処理されません。
- ツールコールは Inkling の invoke タグから OpenAI 形式の `tool_calls` にパースされます。
- 大きなモデル重みはこのリポジトリに含まれません。`Models/` に配置するか `INKLING_MODEL_PATH` を設定してください。
- `python3 serve.py` を直接実行するには、FastAPI、uvicorn、および Inkling 互換の `mlx-lm` ブランチがすでにインストールされている必要があります。
