# vllm-mlx 評価ハーネス

`vllm-mlx` でローカルに起動した OpenAI 互換エンドポイントを使い、GitHub Copilot CLI と Claude Code のプロンプト実行結果を比較するための評価・ベンチマーク用リポジトリです。Playwright MCP を使うブラウザ操作タスク向けのプロンプトと、Apple Silicon 上でのモデル速度ベンチマークを含みます。

## 構成

| パス | 内容 |
| --- | --- |
| `evaluation.sh` | モデルごとに `vllm-mlx serve` を起動し、全プロンプトを Copilot CLI、Claude Code の順に実行します。 |
| `run_eval.sh` | すでに起動済みのモデルサーバーに対して、全プロンプトを実行します。 |
| `benchmarks.sh` | `vllm-mlx-bench` でモデルごとのスループットを測定します。 |
| `bfcl_benchmarks.sh` | `benchmarks/` で成功済みのモデルに対して BFCL を実行します。 |
| `scripts/bfcl_local.py` | BFCL に未登録の `vllm-mlx` ローカル Qwen 系モデルを一時登録して実行するラッパーです。 |
| `prompts/*.txt` | 評価に使うプロンプトです。追加した `.txt` は各ランナーから自動検出されます。 |
| `outputs/` | Copilot CLI / Claude Code の実行結果出力先です。 |
| `server_logs/` | `evaluation.sh` が起動した `vllm-mlx` サーバーのログ出力先です。 |
| `benchmarks/` | ベンチマークの `.txt` ログと `.json` 結果出力先です。 |
| `bfcl_results/` | BFCL の `result/` と `score/` の出力先です。 |
| `bfcl_logs/` | BFCL の generate/evaluate ログ出力先です。 |
| `bfcl_server_logs/` | BFCL 実行時の `vllm-mlx serve` ログ出力先です。 |
| `docs/benchmarks/mac-studio-results.md` | Mac Studio M3 Ultra でのベンチマーク結果サマリです。 |
| `.mcp.json` | Playwright MCP サーバー設定です。 |

## 前提

- macOS / Apple Silicon 環境
- Python 3.12（BFCL の依存関係、特に `numpy==1.26.4` に合わせるため 3.13 ではなく 3.12 を使用）
- `uv`
- `vllm-mlx`
- `vllm-mlx-bench`
- GitHub Copilot CLI
- Claude Code
- Node.js / `npx`（Playwright MCP 用）

Claude Code を直接使う場合は Anthropic 互換エンドポイントが必要です。`vllm-mlx` が OpenAI 互換の `/v1/chat/completions` のみを提供する構成では、Claude Code 用に Anthropic 互換のゲートウェイまたはプロキシを用意してください。

## セットアップ

Python 依存関係は `uv` で管理します。依存追加は `uv add` に統一します。

```bash
uv sync
```

実行時は `uv run` を使います。

Playwright MCP は `.mcp.json` で次のように設定されています。

```json
{
  "mcpServers": {
    "playwright": {
      "type": "local",
      "command": "npx",
      "tools": ["*"],
      "args": ["@playwright/mcp@latest"]
    }
  }
}
```

Claude Code 側に手動で追加する場合は、次を実行します。

```bash
claude mcp add playwright npx @playwright/mcp@latest
```

## 使い方

### 全モデル・全プロンプトを評価する

`evaluation.sh` は `MODELS` に定義されたモデルを 1 つずつ起動し、`prompts/*.txt` をすべて実行します。

```bash
./evaluation.sh
```

各モデルについて、サーバーは次の形式で起動されます。

```bash
vllm-mlx serve <model-repo> \
  --port 8000 \
  --continuous-batching \
  --host 0.0.0.0 \
  --served-model-name <model-name> \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

サーバーの準備完了はログ中の次の文字列で判定します。

```text
Starting server at http://0.0.0.0:8000
```

### 起動済みサーバーに対して評価する

先にモデルサーバーを起動します。

```bash
vllm-mlx serve mlx-community/Qwen3.6-27B-bf16 \
  --port 8000 \
  --continuous-batching \
  --host 0.0.0.0 \
  --served-model-name Qwen3.6-27B-bf16 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

別ターミナルで評価を実行します。

```bash
./run_eval.sh Qwen3.6-27B-bf16
```

`PUBLIC_HOST` と `PORT` は環境変数で上書きできます。サーバーが別ホストで動いている場合は事前に export してください。

```bash
export PUBLIC_HOST=your-server.example.com
export PORT=8000
./run_eval.sh Qwen3.6-27B-bf16
```

### Copilot CLI だけを単発実行する

```bash
export PUBLIC_HOST=your-server.example.com
PORT=8000
COPILOT_PROVIDER_BASE_URL="http://${PUBLIC_HOST}:${PORT}/v1" \
COPILOT_PROVIDER_TYPE=openai \
COPILOT_MODEL=Qwen3.6-27B-bf16 \
  copilot --allow-all -p "$(cat prompts/simple.txt)"
```

### Claude Code だけを単発実行する

```bash
export PUBLIC_HOST=your-server.example.com
PORT=8000
ANTHROPIC_BASE_URL="http://${PUBLIC_HOST}:${PORT}" \
ANTHROPIC_API_KEY=dummy \
ANTHROPIC_AUTH_TOKEN=dummy \
ANTHROPIC_MODEL=Qwen3.6-27B-bf16 \
ANTHROPIC_SMALL_FAST_MODEL=Qwen3.6-27B-bf16 \
  claude --dangerously-skip-permissions -p "$(cat prompts/simple.txt)"
```

## 出力

評価結果は次の命名規則で保存されます。

```text
outputs/output_<runner>__<model>__<prompt_name>.txt
```

例:

```text
outputs/output_copilot__Qwen3.6-27B-bf16__simple.txt
outputs/output_claude__Qwen3.6-27B-bf16__simple.txt
```

`evaluation.sh` では各モデルのサーバーログも保存されます。

```text
server_logs/server_<model>.log
```

ファイル名では、モデル名やプロンプト名に含まれる英数字・`_`・`.`・`-` 以外の文字は `_` に置換されます。

## ベンチマーク

モデルのスループットを測定するには次を実行します。

```bash
PROMPTS=1 MAX_TOKENS=512 TEMPERATURE=0 WARMUP=1 ./benchmarks.sh
```

結果は `benchmarks/` に保存されます。

```text
benchmarks/<model>.txt
benchmarks/<model>.json
```

Mac Studio M3 Ultra での集計結果は `docs/benchmarks/mac-studio-results.md` を参照してください。

### BFCL を実行する

`bfcl_benchmarks.sh` はスクリプト内の `MODELS` に定義されたモデルを対象にします。各モデルごとに `vllm-mlx serve` を起動し、BFCL の generate/evaluate を実行してからサーバーを停止します。

```bash
BFCL_TEST_CATEGORY=single_turn ./bfcl_benchmarks.sh
```

推奨カテゴリを順番に実行する場合は、`run_bfcl_categories.sh` を使います。同時実行を避けるため、スクリプト起動中は lock directory を作成し、別プロセスでの二重起動を拒否します。

```bash
./run_bfcl_categories.sh
```

既定では次の順に実行します。

```text
simple_python
single_turn
multi_turn
```

カテゴリを指定する場合は引数で渡します。

```bash
./run_bfcl_categories.sh simple_python single_turn multi_turn
```

または環境変数でも指定できます。

```bash
BFCL_TEST_CATEGORIES=simple_python,single_turn,multi_turn ./run_bfcl_categories.sh
```

主な環境変数:

| 変数 | 既定値 | 内容 |
| --- | --- | --- |
| `BFCL_TEST_CATEGORY` | `single_turn` | BFCL のテストカテゴリ。例: `simple_python`, `single_turn`, `all_scoring` |
| `BFCL_RUN_ID` | 実行開始時刻 | BFCL ログファイル名に付ける実行 ID |
| `BFCL_PROJECT_ROOT` | `$PWD/bfcl_results` | BFCL の `result/` と `score/` の保存先 |
| `BFCL_NUM_THREADS` | `1` | BFCL の同時リクエスト数 |
| `BFCL_ALLOW_OVERWRITE` | `0` | `1` にすると既存 result を上書き |
| `BFCL_PROMPT_MODE` | `0` | `1` にすると BFCL の Qwen prompt-mode handler を使用 |
| `BFCL_TIMEOUT_SERVER` | `900` | サーバー起動待ちのタイムアウト秒数 |
| `BFCL_TIMEOUT_GENERATE` | `36000` | BFCL generate のタイムアウト秒数 |
| `BFCL_TIMEOUT_EVALUATE` | `600` | BFCL evaluate のタイムアウト秒数 |
| `BFCL_READY_URL` | `http://${PUBLIC_HOST}:${PORT}/v1/models` | サーバー起動確認に使う OpenAI 互換エンドポイント。応答内の model ID が実行対象と一致することも確認 |
| `BFCL_DRY_RUN` | `0` | `1` にすると対象モデルの表示だけを行い、サーバー起動や BFCL 実行はしない |
| `BFCL_TEST_CATEGORIES` | 未指定 | `run_bfcl_categories.sh` で順番に実行するカテゴリ。カンマ区切りまたは空白区切り |
| `BFCL_RUN_ID_PREFIX` | 実行開始時刻 | `run_bfcl_categories.sh` がカテゴリごとの `BFCL_RUN_ID` に使う接頭辞 |
| `BFCL_CONTINUE_ON_ERROR` | `0` | `1` にするとカテゴリ失敗後も次カテゴリを続行 |
| `BFCL_CATEGORY_LOCK_DIR` | `.bfcl_categories.lock` | `run_bfcl_categories.sh` の二重起動防止 lock directory |
| `PUBLIC_HOST` | `localhost` | BFCL が接続する OpenAI 互換エンドポイントのホスト名 |
| `PORT` | `8000` | `vllm-mlx serve` のポート |

出力は次の場所に保存されます。

```text
bfcl_results/result/<model>/...
bfcl_results/score/<model>/...
bfcl_results/score/data_overall.csv
bfcl_results/score/data_live.csv
bfcl_results/score/data_non_live.csv
bfcl_results/score/data_multi_turn.csv
bfcl_logs/generate_<model>__<category>__<run_id>.log
bfcl_logs/evaluate_<model>__<category>__<run_id>.log
bfcl_server_logs/server_<model>__<category>__<run_id>.log
```

ログファイル名には `BFCL_TEST_CATEGORY` と `BFCL_RUN_ID` が含まれるため、`BFCL_PROJECT_ROOT` を変えずに複数カテゴリを実行してもログは上書きされません。任意の実行 ID を付けたい場合は次のように指定します。

```bash
BFCL_RUN_ID=trial01 BFCL_TEST_CATEGORY=simple_python ./bfcl_benchmarks.sh
```

BFCL 公式の対応モデル表には、このリポジトリで使っている `mlx-community/Qwen3.5...` / `Qwen3.6...` 系 ID が含まれていないため、`scripts/bfcl_local.py` で BFCL の Qwen handler に一時登録して実行します。既定では function-call handler を使い、必要に応じて `BFCL_PROMPT_MODE=1` で prompt-mode に切り替えます。

## プロンプトの追加

新しい評価シナリオは `prompts/` 配下に `.txt` として追加します。

```bash
mkdir -p prompts
vi prompts/new_scenario.txt
```

`evaluation.sh` と `run_eval.sh` は `prompts/*.txt` を自動的に読み込みます。

## 注意事項

- `evaluation.sh` は各プロンプトを Copilot CLI、Claude Code の順に実行します。
- `CLIENT_TIMEOUT_SEC` を超えたクライアントプロセスは watchdog により終了されます。
- `evaluation.sh` はモデルごとにサーバーを起動・停止します。
- サーバー停止は記録した PID に対する `TERM`、必要に応じて `KILL` で行います。
- スクリプトは macOS 互換を意識しており、GNU 専用の `timeout`、`setsid`、`date -Is` には依存しません。
