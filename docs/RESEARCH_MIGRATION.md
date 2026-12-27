# 調査・移行判断記録（2026-12-27）
## リポジトリの照合
旧・新（空）はGitHub接続で読み取り可能。照会時点で双方Public。旧リポジトリの全操作は読み取りのみ。旧仕様の10軸は正式追加仕様であり、3層と矛盾しない。12/24の17ペア記載は追補で36直接候補探索に拡張され、未取得や合成は発注可能としない。旧研究枝の変更を新運用の承認と解釈しない。
旧RRL参照ツリーは463 blobを全件列挙、docs配下77 Markdown、取得した文書・主要Python・EA等230ファイルをGit blob SHAで照合し230一致。全ファイル対応は source-manifest.json、文献・知見の原文所在は research-index.json。原文の規範を新仕様に重複転載せず固定コミットを参照。RRL（Moody & Saffell 2001 DOI:10.1109/72.935097）は有限2段階の研究実装であって論文の再現や性能保証ではない。
 
|未マージPR|確認・扱い|
|---|---|
|#16 Dot 独立研究|7変更すべてRRL基線とblob一致。DFX-001、介入、オプション期限等は資料として引継ぎ。前向き検証が必要|
|#14 無料AI比較|13変更中3 blob同一、他10は後続差分を伴う。古いPRで上書きしない。旧無料AI評価・後続修正を移行台帳へ、プロバイダー実接続は未移植|
|#28 監査・方向予測|23変更中7 blob同一、残りは後続RRL上で変更。日次増分/方向予測研究の定義・計算を継承|
|#29 RRL|20変更すべて同一、基線。純粋数学を継承、学習パイプラインは接続待ち|
 
## Strategy lineage
旧12は `fxiii/registry.py` の native_mapping に対応を一対一記録。旧6+追加6。新direction上の recorded/ID は既存実記録の方向参照であり、旧個別執行式の再実装とは区別する。
派生の移行単位：multiscale_pullback、pullback_ai_anchor、pullback_role_matrix、frequency/frequency_focus、volume/relative_volume、independent_strategies、exit_research_v2、edge_study/new_mechanisms、risk_experiment、opportunity_research、market_mood、Polymarket内部加工、unified/nextgen登録、AI disagreement/quality、TimesFM、RRL/forecast。すべて参照コードのblobと記録DBを保全する対象。静的方向・退出等を実装済み、動的方向案と構成全レコードの照合・完全移植は生DB待ち。M_FIXING,N_RELATIVE,O_RESIDUAL,P_SURPRISE,Q_VOLATILITY,U_CARRY_UNWIND,V_LIQUIDITY 等を廃棄しない。旧資料が未実証の仮説を承認済みに変更しない。
 
## 保存、廃止・再設計
|対象|判断・理由|
|---|---|
|旧UI/19画面・旧DOM ID|移植しない。新UIで可視化・見やすさを優先。履歴データは保持|
|旧ドキュメントの重複仕様、時点別CHANGELOG/CURRENT_STATUS等|現行規範として転載しない。参照コミット・索引に保存。旧決定の上書きはしない|
|固定12主分類|研究の主軸廃止、正式10軸の方向と対照へ。元の意味・個別執行・実験の照合は残す|
|旧注文/EA/コマンド配備、予算のハードコード|移植しない。操作干渉・過去予算の誤適用を防止。新独立実装が必要|
|旧過去試行、旧モデル、研究資料、未マージ戦略・派生|削除しない。原本スナップショット分離。完全移植未完と明示|
 
## 原本照会手順
Windowsの `scripts/inspect-windows.ps1` は候補EAとプロセス、DB件数を非破壊に調査。プロファイルは保存状態で実稼働証拠ではない。次に `python -m fxiii.migrate` で別ディレクトリへSQLite read-onlyバックアップ、全表件数・内容・整合性・sha256を照合。監査ZIPを任意に追加しアーカイブの各件数と動的方向ソースを保存。Windows側から11 DBのスナップショット検証成功との実行結果を受領。個別の内容・候補登録の直接確認は未完了であり、次の閲覧用集計を要求する。秘密や生データはPublicのGitHubへアップロードしない。

## v0.1.1 追加監査
旧ソースZIPの不一致に対し、core.autocrlf=trueのgit archiveで改行変換が生じることを再現した（ユーザー環境の設定値は未確認）。原本のgit cat-fileによるblob照合に変更。WAL移行テストのSQLite接続終了漏れを修正。既存の移行済みDBは再コピーしない。保存ハッシュ及び全表件数を再確認した後、旧meshとnextgenの登録構成・ルール・履歴を別領域に集計し、件数を照合。実環境の全戦略の同等性証明はまだ行っていない。
