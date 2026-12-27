# Fxiii
Windows向けFX研究・自動売買システムの新規プロジェクト。現在は **v0.4.0 研究専用・発注不可**。旧 Fx_II、MT4、他EAの変更・停止は行わない。

- 唯一の現行仕様: [docs/SPECIFICATION.md](docs/SPECIFICATION.md)
- 調査・移行判断: [docs/RESEARCH_MIGRATION.md](docs/RESEARCH_MIGRATION.md)
- 引き継ぎ: [docs/HANDOVER.md](docs/HANDOVER.md)
- 原本台帳: [docs/source-manifest.json](docs/source-manifest.json)

Python 3.13 / 標準ライブラリのみ。ローカル起動（Windows含む）:
```powershell
python -m unittest discover -s tests -v
python -m fxiii.web
```
http://127.0.0.1:8766 。既存Fx_IIの8765は変更しない。実APIは無効、発注用MT4接続なし。設定とDBはリポジトリ外。

旧DBの検証済みコピーがある場合は `python -m fxiii.legacy_archive --snapshot <保存済みディレクトリ> --output <新規閲覧用ディレクトリ>`。原本・コピーを変更せず口座別に旧記録を集計する。閲覧は `python -m fxiii.web --archive <閲覧用ディレクトリ>/partition-001`。生データを共有しない。

旧閲覧用ルート全体を `python -m fxiii.web --archive <archive-view>` に指定すると区分切替可能。旧ID全照合は `python -m fxiii.lineage --snapshot <snapshot> --archive <archive-view> --output <new-lineage>`。lineage.local.jsonはローカル限定。

派生戦略の配置照合: `python -m fxiii.derived.registry --input <mesh-lineage-share.json> --output <new-registry>`。旧記録の再計算: `python -m fxiii.derived.replay --snapshot <snapshot> --lineage <mesh-lineage-share.json> --output <new-replay>`。ダッシュボードへ `--derived-registry <new-registry>` を指定可能。いずれも実績の新規認定・発注を行わない。現行の制約は仕様書を参照。

第2層の基準検証: `python -m fxiii.backtest --snapshot <snapshot> --output <new-output>`。読み取り専用市場入力・仮想サイクル: `python -m fxiii.runtime --home <research-home> --output <new-output> --spread-cap-pips 2.5`。既存ブリッジの市場CSVのみを読む。表示はwebへ同じ `--home` を指定。API・発注・EA変更は行わない。
