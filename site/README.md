# 実験まとめページの更新方法

公開先：[Yoshiharu23.github.io/Learning/](https://Yoshiharu23.github.io/Learning/)

実験の説明・結果・考察を1ページにまとめ、実行コードをPythonファイルとして管理します。GitHub Pagesには静的なHTML・CSS・JavaScript・図・ダウンロード用コードを公開します。Web開発デモのサーバー処理はGitHub Pagesでは実行しません。

## ファイルの役割

| ファイル | 編集する内容 |
| --- | --- |
| 各テーマの`experiments/*.py` | 実験のコード。今後はこちらを直接編集する |
| `site/experiments.json` | 目的・方法・結果・考察、出典、図、コードへの参照 |
| 各テーマの`figures/`・`results/` | 掲載する図、設定、評価値や集計結果 |
| `site/template.html` | ページ全体の構造 |
| `site/style.css`・`site/app.js` | 見た目、検索、分野別表示、詳細の開閉 |
| `scripts/build_site.py` | 上記から`_site/`を生成。Python標準ライブラリのみで動く |
| `.github/workflows/pages.yml` | PRで整合性とビルドを確認し、mainへの更新で公開する |

`_site/`は自動生成物なので、直接編集せずGitにも追加しません。実行結果の要約はJSONから生成し、図・Pythonファイルは参照元からコピーするため、コードを二重に編集する必要はありません。

## 次の実験を追加する

1. テーマの`experiments/`にPythonファイルを追加する。既存のNotebookを使い続ける場合も、公開用の実行コードはPythonへ整理する。
2. 実験を実行して図・指標・設定を保存する。生成時にページ側から実験を自動実行する仕組みにはしていない。
3. `site/experiments.json`の`experiments`に1件追加する。既存レコードを型として使える。
4. `purpose`に目的、`method`にデータ・前処理・条件、`results`に観測値、`discussion`に解釈と限界を書く。
5. `code`にPythonのパス、`figures`に画像と説明、`report`に実行手順のあるREADME等を指定する。Notebookがなければ`notebooks`は空配列にする。
6. ローカル確認後にPRを作成する。mainへマージされると公開ワークフローが動く。

数値はコードの出力や保存ログを確認して記入します。学習データとテストデータ、実測と架空の設計例、保存済み結果と新たな実験を区別してください。結果の見出し`finding`には、読んだ人に最初に伝えたい観測を短く書きます。

## ローカルで確認する

Python 3.9以上の標準ライブラリだけでページを生成できます。リポジトリのルートで実行します。

```bash
python3 -m unittest discover -s tests -v
python3 scripts/build_site.py
python3 -m http.server 8000 --directory _site
```

[http://localhost:8000](http://localhost:8000) を開きます。GitHubのコード参照リンクを作業ブランチに向けたい場合は、生成時に`--ref feature/learning-github-pages`を指定します。図・CSS・ダウンロードリンクは相対パスなので、`/Learning/`配下でも利用できます。

## Python実験の実行

各テーマの`requirements.txt`を使い、テーマごとに仮想環境を用意してください。必要なPythonバージョンはテーマごとの要件に従います。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r machine-learning/linear-hard-margin-svm/requirements.txt
python machine-learning/linear-hard-margin-svm/experiments/hard_margin_svm_learning_process.py
```

移行したPythonファイルでは、`plt.show()`の図をテーマ内の`results/<スクリプト名>/figure-01.png`等へ保存します。`LEARNING_OUTPUT_DIR`で保存先を変え、`LEARNING_SHOW_PLOTS=1`で対話表示も有効にできます。既存の掲載図は変更していません。再実行した図をWebへ載せる際は、選んだ図を`figures/`へ保存してJSONを更新してください。

世界モデル3本は依存・データ・GPU・元コードの保存パスを確認してから使うスナップショットです。今回の移行では`!pip`の自動実行をコメント化し、暗黙の`display`を標準出力へ置き換えています。後半の元コードにはIPythonの表示関数のimportも残っています。`/content/`などのパスと同名評価関数の再定義も残しているため、[再現性の記録](../projects/world-model-2025/REPRODUCIBILITY.md)を先に確認してください。今回はGPU実験を再実行していません。

## 既存Notebookの扱い

既存11本は参考資料として、内容を変更せず保持しています。Pythonへの初回移行には次を使用しました。

```bash
python3 scripts/export_notebooks.py
```

このコマンドは既存のPythonファイルを上書きしません。移行後はPythonが編集対象です。`--overwrite`はPython側の編集内容を元Notebookで置き換えるため、意図して移行をやり直す場合だけ使います。

`%matplotlib inline`などの表示指定、`!pip`などのNotebook専用行はコメントへ変換し、セル順と数値処理を維持しました。学習用のCPU実験8本はPythonファイルとして実行できることを確認しました。世界モデル3本は構文確認と保存CSVの再集計のみです。

## GitHub Pagesの公開

リポジトリのPages公開元はGitHub Actionsを使用します。PRではビルドと成果物の作成まで実行し、公開ジョブはmainだけで動きます。外部サービスのキーは不要です。公開ワークフローは、サイトの生成・整合性を検証し、GPU学習や数値実験の再実行はしません。

[GitHub公式：カスタムワークフローを使用する](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)

## 今回の移行で確認したこと

- 11本のNotebookに対応するPythonコードと、全テーマのページ収録。
- CPU実験8本の実行、図の保存、元のassertの通過。
- 世界モデル3本のPython構文と、保存CSV・集計JSONの一致。
- Web生成、内部リンク、画像、コードのダウンロード先、元Notebookを公開成果物に含めないこと。
- PC・スマートフォン幅での検索、分野別表示、詳細開閉、直接リンク、横スクロールの有無。

数値実験の実行環境はPython 3.9.6、NumPy 2.0.2、SciPy 1.13.1、Matplotlib 3.9.4、pandas 2.3.3、scikit-learn 1.6.1です。正則化の掲載値は元の固定環境・保存JSONを引き続き出典とし、ページ作成時の再実行値で置き換えていません。
