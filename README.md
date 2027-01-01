# Fxiii

新しい研究経路は **通貨の相対収益を直接予測する方式（v0.8.0）** です。既存の階層やメッシュの選択処理を通さず、8通貨・21ペアの取引費用と円建て損益を比較します。利益は未検証で、デモ・実口座の発注機能はありません。

`python -m fxiii.portfolio --help` で計画作成、オフライン再生、保存済みデモ気配の確認方法を表示します。研究ではPython 3.13、NumPy、pandasを使います。[仕様書](docs/SPECIFICATION.md)に準備条件、比較方法、リスク上限、制約を記載しています。実データと研究設定は手元に保管してください。自動テストはGitHub Actionsで実施します。

## 既存の観測と研究資料

連続非発注観測は `python -m fxiii.forward --spread-cap-pips 2.5`。UIを同時起動する。研究専用AIは承認済みローカル設定に限り `--research-ai` を追加する。既定研究領域に forward.stop を置くと次周期前に終了する。
既存の観測経路は引き続き研究専用・発注不可。

- 唯一の現行仕様: [docs/SPECIFICATION.md](docs/SPECIFICATION.md)
- 調査・移行判断: [docs/RESEARCH_MIGRATION.md](docs/RESEARCH_MIGRATION.md)
- 引き継ぎ: [docs/HANDOVER.md](docs/HANDOVER.md)
- 原本台帳: [docs/source-manifest.json](docs/source-manifest.json)

旧仮想決済の照合は `python -m fxiii.exit_replay --snapshot <snapshot> --output <新規ディレクトリ>`。独立反証は `python -m fxiii.holdout --input <ローカルJSON> --output <新規ディレクトリ>`。入力は kind（native または rrl）、as_of（UTC秒）、rows、rrl の場合は start（登録UTC秒）。各行の契約は [holdout.py](fxiii/holdout.py) と仕様2.1.2を参照。

Python 3.13 / 標準ライブラリのみ。ローカル起動（Windows含む）:
```powershell
python -m fxiii.web
```
http://127.0.0.1:8766 。既存Fx_IIの8765は変更しない。実APIは無効、発注用MT4接続なし。設定とDBはリポジトリ外。

旧DBの検証済みコピーがある場合は `python -m fxiii.legacy_archive --snapshot <保存済みディレクトリ> --output <新規閲覧用ディレクトリ>`。原本・コピーを変更せず口座別に旧記録を集計する。閲覧は `python -m fxiii.web --archive <閲覧用ディレクトリ>/partition-001`。生データを共有しない。

旧閲覧用ルート全体を `python -m fxiii.web --archive <archive-view>` に指定すると区分切替可能。旧ID全照合は `python -m fxiii.lineage --snapshot <snapshot> --archive <archive-view> --output <new-lineage>`。lineage.local.jsonはローカル限定。

派生戦略の配置照合: `python -m fxiii.derived.registry --input <mesh-lineage-share.json> --output <new-registry>`。旧記録の再計算: `python -m fxiii.derived.replay --snapshot <snapshot> --lineage <mesh-lineage-share.json> --output <new-replay>`。ダッシュボードへ `--derived-registry <new-registry>` を指定可能。いずれも実績の新規認定・発注を行わない。現行の制約は仕様書を参照。

第2層の基準検証: `python -m fxiii.backtest --snapshot <snapshot> --output <new-output>`。読み取り専用市場入力・仮想サイクル: `python -m fxiii.runtime --home <research-home> --output <new-output> --spread-cap-pips 2.5`。既存ブリッジの市場CSVのみを読む。表示はwebへ同じ `--home` を指定。API・発注・EA変更は行わない。
