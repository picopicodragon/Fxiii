# Fxiii
Windows向けFX研究・自動売買システムの新規プロジェクト。現在は **v0.1.0 研究専用・発注不可**。旧 Fx_II、MT4、他EAの変更・停止は行わない。

- 唯一の現行仕様: [docs/SPECIFICATION.md](docs/SPECIFICATION.md)
- 調査・移行判断: [docs/RESEARCH_MIGRATION.md](docs/RESEARCH_MIGRATION.md)
- 引き継ぎ: [docs/HANDOVER.md](docs/HANDOVER.md)
- 原本台帳: [docs/source-manifest.json](docs/source-manifest.json)

Python 3.13 / 標準ライブラリのみ。ローカル起動（Windows含む）:
```powershell
python -m unittest discover -s tests -v
python -m fxiii.web
```
http://127.0.0.1:8766 。既存Fx_IIの8765は変更しない。実API・MT4接続なし。設定とDBはリポジトリ外。
