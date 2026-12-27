# Fxiii 開発ルール
- Fx_IIは一切変更しない。既存MT4/EA/データに停止、再起動、配置、上書きは禁止。Windows実作業はPowerShellでまとめる。
- 実口座・デモ送信なしの初期基盤。研究結果から実行権を作らない。実口座は明示承認。
- 仕様は docs/SPECIFICATION.md のみ。工程の状態は HANDOVER.md、資料照合は RESEARCH_MIGRATION.md と固定原本台帳。
- 秘密・稼働DBはリポジトリに含めない。合成データは試験専用、過去実測と混同しない。
