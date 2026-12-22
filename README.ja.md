# Nemotron Labs Cascade 3 30B A3B — GGUF ビルドと評価

[English](README.md) · **日本語**

[NVIDIA配布モデル](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/69f8b672dd1512d2c3025183798d2276ef400c52) からBF16と量子化14版を作成した際のスクリプト、校正統計、評価記録です。全15モデルは [Hugging Face](https://huggingface.co/spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) からダウンロードできます。[モデルのライセンス](MODEL-LICENSE)はOpenMDW 1.1です。[校正データの出典と利用条件](imatrix/SOURCES.md)も参照してください。

## ライセンス

このプロジェクト独自のスクリプトには [MIT License](LICENSE) を適用します。モデルには [OpenMDW 1.1](MODEL-LICENSE) が適用されます。校正・評価に使用した第三者のコードや文書は、[各出典のライセンス](imatrix/SOURCES.md)に従います。`benchmarks/g4-study/mix.txt` は [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f) のソースを抜粋して組み合わせたものです（[MIT](imatrix/llama.cpp-LICENSE)）。

## ビルド

Windows x64、PowerShell 7、Git、uv、Python 3.11、llama.cpp b13598 CUDA 13.5を使用。事前に [common.ps1](scripts/common.ps1) の実行ファイルとモデルのパスを環境に合わせてください。全15本の出力だけで約312 GB必要です。入力・キャッシュ・一時領域は別途必要です。

プロジェクト直下で順に実行します。02は不足する元モデルを取得します。06の代わりに、同梱した3分割のImportance Matrixを復元してSHA-256を照合します。独自に再生成するとQ3A〜C用のハッシュ検査に一致しない場合があります。

```powershell
$ErrorActionPreference = 'Stop'
.\scripts\00-check-environment.ps1
.\scripts\01-setup-python.ps1
.\scripts\02-download-model.ps1
.\scripts\03-convert-bf16.ps1
. .\scripts\common.ps1
$env:Path="$bin;$cuda;$env:Path"
Invoke-Checked $py scripts/restore-imatrix.py
.\scripts\04-quantize-q4-mixed.ps1
.\scripts\05-quantize-q5-mixed.ps1
.\scripts\07-quantize-iq4-mixed.ps1
.\scripts\quantize-q4km.ps1
.\scripts\quantize-q8.ps1
.\scripts\quantize-q3abc.ps1
Invoke-Checked $py scripts/e-build.py $bin
Invoke-Checked $py scripts/g-build.py $bin
Invoke-Checked $py scripts/g-build.py $bin --gpu
Invoke-Checked $py scripts/g-build.py $bin --g4-cache
Invoke-Checked $py scripts/g3.py build 0 3
Invoke-Checked $py scripts/g4.py build kl_gain6
Invoke-Checked $py scripts/g4.py build kl_gain10
```

E以降は同梱の感度順位と選定結果を利用します。G4-Expertsは試作、G4-kl_gain10-Expertsは最終版です。再実行時は既存の出力・キャッシュと分けてください。

## 評価記録

| 対象 | データ |
|---|---|
| 15モデル | [ファイルサイズ](benchmarks/models.csv)・[BF16基準の精度](benchmarks/quality.csv) |
| llama-bench・サーバー | [速度](benchmarks/speed.csv)・[VRAM](benchmarks/memory.csv)・[初動](benchmarks/smoke.csv)・[配置試験](benchmarks/residency.csv) |
| 量子化 | [Q4_K_Mの代替型](benchmarks/quantize-Q4_K_M-20261222-180231-402-fallback.csv)・[Q3容量調査](benchmarks/q3-20261222-185220-185/sizes.csv) |
| 感度と候補 | [E](benchmarks/e-study/ranking.csv)・[G3](benchmarks/g3-study/ranked.csv)・[G4感度](benchmarks/g4-study/ranking.csv)・[G4組合せ](benchmarks/g4-study/groups.csv) |
| コーディング | [1,668件](benchmarks/oc-eval/results.csv)・[集計](benchmarks/oc-eval/summary.csv)・[ペア比較](benchmarks/oc-eval/paired.csv)・[VRAM](benchmarks/oc-eval/vram.csv) |
| OpenCode | [CLI実測](benchmarks/oc-live/results.csv)・[設定例](benchmarks/oc-live/opencode-g3.example.json) |

速度はtokens/s、メモリはMiB。RTX 5090 32GBで測定し、16GB・24GBは使用量から推定しました。速度・初動CSVの旧ファイル名には現在の先頭文字列 `Nemotron-Labs-` がありません。配置試験でのG4は試作、oc-eval内のG4は最終版です。

### G3の起動

```powershell
. .\scripts\common.ps1
$env:Path="$bin;$cuda;$env:Path"
& "$bin\llama-server.exe" -m "$out\Nemotron-Labs-Cascade3-G3-Experts.gguf" -ngl 99 --n-cpu-moe 0 --fit off -ot token_embd.weight=CUDA0 -c 32768 -np 1 -fa on -b 512 -ub 256 -ctk q8_0 -ctv q8_0 --reasoning on --reasoning-budget 1024 --jinja --host 127.0.0.1 --port 8080 --alias cascade3
```

追加評価には外部依存があります。コード採点には [HumanEval](https://github.com/openai/human-eval) のHumanEval.jsonl.gz、[HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack) のPython版をpack.parquetとして benchmarks/oc-eval に配置します。duckdb、Wasmtime 51.0.0、[CPython WASI](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.15.3) のwasi/python.wasmとwasi/libも必要です。OpenCode試験には benchmarks/oc-live/cli にCLI 1.19.6のWindows x64版が必要です。実行環境、ダウンロードした問題、個人設定、セッションログは含みません。デモはoc-live.pyでq32cを作成した後に使用します。
