# Nemotron Labs Cascade 3 30B A3B — GGUF builds and benchmarks

**English** · [日本語](README.ja.md)

[Download the 15 GGUF models on Hugging Face](https://huggingface.co/spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF). The model card includes recommendations for GPUs with 16, 24, or 32 GB of VRAM.

This repository contains the scripts, calibration statistics, and benchmark results for the BF16 conversion and 14 quantized variants of [NVIDIA’s original model](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/69f8b672dd1512d2c3025183798d2276ef400c52).

## Licenses

The project's original scripts use the [MIT License](LICENSE). The models are distributed under [OpenMDW 1.1](MODEL-LICENSE).

Third-party code and documentation used for calibration and evaluation remain subject to their [respective licenses](imatrix/SOURCES.md). The file `benchmarks/g4-study/mix.txt` combines excerpts from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f) under its [MIT License](imatrix/llama.cpp-LICENSE).

## Build the models

We used Windows x64, PowerShell 7, Git, uv, Python 3.11, and llama.cpp b13598 with CUDA 13.5. Set the paths to the executables and source model in [common.ps1](scripts/common.ps1) before running the build. The 15 output files alone require about 312 GB. Allow additional space for the source model, caches, and temporary files.

Run the commands below in order from the repository root. Step 02 downloads any missing source model files. The restore script replaces step 06 by reassembling the bundled importance matrix from three parts and verifying its SHA-256 hash. A matrix generated locally may fail the hash check for Q3A, Q3B, and Q3C.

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

Variant E and the G series use the included sensitivity rankings and selection results. `G4-Experts` is the prototype and `G4-kl_gain10-Experts` is the final version. Use separate output and cache directories for subsequent builds.

## Benchmark data

| Category | Files |
|---|---|
| All 15 models | [File sizes](benchmarks/models.csv) · [Quality relative to BF16](benchmarks/quality.csv) |
| llama-bench and server tests | [Throughput](benchmarks/speed.csv) · [VRAM](benchmarks/memory.csv) · [Time to first token](benchmarks/smoke.csv) · [GPU residency](benchmarks/residency.csv) |
| Quantization | [Q4_K_M fallbacks](benchmarks/quantize-Q4_K_M-20261222-180231-402-fallback.csv) · [Q3 size estimates](benchmarks/q3-20261222-185220-185/sizes.csv) |
| Sensitivity and variant selection | [E rankings](benchmarks/e-study/ranking.csv) · [G3 candidates](benchmarks/g3-study/ranked.csv) · [G4 sensitivity](benchmarks/g4-study/ranking.csv) · [G4 combinations](benchmarks/g4-study/groups.csv) |
| Coding | [All 1,668 runs](benchmarks/oc-eval/results.csv) · [Summary](benchmarks/oc-eval/summary.csv) · [Paired comparisons](benchmarks/oc-eval/paired.csv) · [VRAM](benchmarks/oc-eval/vram.csv) |
| OpenCode | [CLI results](benchmarks/oc-live/results.csv) · [Example configuration](benchmarks/oc-live/opencode-g3.example.json) |

We measured throughput in tokens per second and memory in MiB on a 32 GB RTX 5090. Recommendations for 16 GB and 24 GB GPUs are estimates based on observed memory use.

The filenames in `speed.csv` and `smoke.csv` predate the `Nemotron-Labs-` prefix. In `residency.csv`, G4 refers to the prototype. In `oc-eval`, G4 refers to the final version.

## Run G3 with OpenCode

```powershell
. .\scripts\common.ps1
$env:Path="$bin;$cuda;$env:Path"
& "$bin\llama-server.exe" -m "$out\Nemotron-Labs-Cascade3-G3-Experts.gguf" -ngl 99 --n-cpu-moe 0 --fit off -ot token_embd.weight=CUDA0 -c 32768 -np 1 -fa on -b 512 -ub 256 -ctk q8_0 -ctv q8_0 --reasoning on --reasoning-budget 1024 --jinja --host 127.0.0.1 --port 8080 --alias cascade3
```

## Additional evaluation dependencies

- **Code grading** — Place `HumanEval.jsonl.gz` from [HumanEval](https://github.com/openai/human-eval) and the Python split of [HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack) under `benchmarks/oc-eval/`. Name the latter file `pack.parquet`.
- **Test runtime** — Install DuckDB and Wasmtime 51.0.0. Place `wasi/python.wasm` and `wasi/lib` from [CPython WASI](https://github.com/brettcannon/cpython-wasi-build/releases/tag/v3.15.3) under `benchmarks/oc-eval/`.
- **OpenCode tests** — Install the Windows x64 build of OpenCode CLI 1.19.6 under `benchmarks/oc-live/cli/`. Use `oc-live.py` to create the `q32c` test environment before running the demo.

The repository excludes the runtime environments, downloaded benchmark problems, personal settings, and session logs.
