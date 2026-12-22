# コード校正データの出典と再現方法

coding.txt は下記のソースコードとドキュメントから抜粋し、コメントヘッダーの一部を取り除き、トークン単位で分割して順序を組み替えたローカル校正用データ。ファイル別の抽出位置、ハッシュとコミットは [coding.json](coding.json) に記録している。著作権とライセンスは各リポジトリの表記に従う。

- [Laravel Framework](https://github.com/laravel/framework/tree/2543302ad08daa6f50d3c1631ec50cbb664f2d69) の PHP 実装とテスト。Taylor Otwell ほか、[MIT](sources/laravel/LICENSE.md)。
- [React 日本語版](https://github.com/reactjs/ja.react.dev/tree/d58449a339c0e06fb735380d321c4d2164471033) の TSX コンポーネントと日本語の学習教材。React ドキュメント執筆者と日本語翻訳者、[CC BY 4.0](sources/react-ja/LICENSE-DOCS.md)。
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f) の Python テスト、エージェント評価コード、英語ドキュメント。llama.cpp contributors、[MIT](llama.cpp-LICENSE)。

プロジェクトルート を起点に、上記コミットをそれぞれ imatrix/sources/laravel、imatrix/sources/react-ja、llama.cpp に配置する。React は src/components と src/content/learn を使用する。データ抽出に外部コードの実行や非公開プロジェクトの読み取りは必要ない。

```powershell
. .\scripts\common.ps1
& $py scripts\coding-corpus.py "$model\tokenizer.json"
.\scripts\06-create-imatrix.ps1 -Corpus .\imatrix\coding.txt -Chunks 128 -CpuMoe 32
.\scripts\07-quantize-iq4-mixed.ps1
```

乱数シード13598。校正対象の構成比は Laravel 25%、TSX 25%、Python 20%、日本語15%、英語15%を目安にした。結合後65,771トークン（特殊トークンを追加しない場合）のうち、512 × 128 トークン分を llama-imatrix に渡す。評価用 gguf_reader.py は抽出対象外。モデル、コーパス、パラメーターを変更するときは古い imatrix.gguf と IQ4_NL モデルの保存先を分けること。
