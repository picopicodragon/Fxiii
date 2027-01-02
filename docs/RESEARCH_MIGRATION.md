# 調査・移行判断記録（2026-12-27）

## v0.8.7　気配品質・数量・選択の研究資料

- [HistDataのデータ仕様と空白の説明](https://www.histdata.com/f-a-q/) と [同社の配信サイトのFAQ](https://ftpsite.histdata.com/f-a-q/) に合わせ、M1はBidの証拠に限定する。未更新と原本欠損の識別には限界がある。Askを固定スプレッドで作る案を退けた。
- [楽天MT4の取引時間](https://www.rakuten-sec.co.jp/web/fx/mt4/session.html) と [取引ルール](https://www.rakuten-sec.co.jp/web/fx/mt4/rule.html) を照合。既存の時間帯・夏時間・数量単位、両側気配と遅延後の再検査を維持する。公表日程だけでは過去の全例外休場や実際の流動性を証明できない。[BISのポンド急変調査](https://www.bis.org/publications/sterling-flash-event-7-october-2016) の時間帯に関する指摘を踏まえ、時間帯別集計を採用した。特定時間帯の一律除外は保留。
- [Moreira・Muirの変動率に応じた配分研究](https://www.nber.org/papers/w22208) から高変動時の縮小を比較に入れた。FXの特定ペアでの改善は未検証。下落・連敗と相関を使う係数、期間、損失上限は本研究の仮定。元の安全上限を超える増額は行わない。
- [scikit-learnの費用に応じた判断閾値](https://scikit-learn.org/stable/modules/classification_threshold.html) と [選択的分類の研究](https://proceedings.neurips.cc/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf) を参考に、損失の推定、判定、見送りで失う利益、対象割合を分離した。独立同分布に依存する性能保証は転用しない。時系列順で確定した結果を使い、外部モデルの追加や再学習サービスへの送信は行わない。
- Dot #1の同一時刻の対照、費用の完全性、候補外・見送り・欠測の区別を採用。取得時点を保証できない外部金利や相場急変後の集計は予測入力から除外する。既存の研究枝に新しい未統合提案は確認されなかった。

- [Itoほか、外国為替の三角取引と執行リスク](https://www.nber.org/papers/w26706) を参照。同じ分に複数の換算経路が存在しても同時約定可能性や元ペアの実価格を保証できない。間接価格は保有継続の仮説の照合に限定し、執行や終値に置き換えない。

## 2026-12-28 追加照合
固定e1fd145の exit_research_v2.mature / exit_reason と edge_study.mature / reason を参照。既存の部分決済関数を共通化し、旧保存済み仮想入口以降を fxiii.exit_replay で照合。旧判定の thesis_at は記録を使用。edge/exit_v2 の独立原理や既存候補由来の方向生成、FOCUS・SKIPの予約と除外、PRICE_TRENDの由来、キャリー再構成は別途検証が必要なため pending を維持。

Dot #1 の共通観測と費用ストレスを独立診断として採用。旧式の腕別採取は原本比較用に残す。RRLは学習期のみの資料からホールドアウトを合成しない。TFXは初回取得時刻・公開条件・銘柄規格の検証待ち。DFX-002/003は必要な時点別資料不足で保留。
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

## v0.2.0 原本と戦略移植の追加照合
2026-12-27 Windows v0.1.1 で11 DB全表件数/保存ハッシュ一致、旧ZIP 463ファイル全一致、11回帰合格との実行結果を受領。添付ZIPの全blobをAI側で独立再照合し、固定e1fd145の原本と一致。旧2区分の集計を取得したが、実登録ID一覧の検証はローカルのlineage実行が必要。口座別の実件数・ID・生データはGitHubへ転載せず、ローカル照合台帳とユーザー報告で保持する。旧リポジトリのopen PR #14/#16/#28/#29のheadが既調査の値から変わっていないことを再確認。

|旧戦略|旧計算出典|新しい独立方向（旧観測のrecorded/IDとは別）|状態|
|---|---|---|---|
|A_TREND|strategy_research.hypothesis/evaluate|source/native/A_TREND|候補・仮想サイズ・ストレス式移植|
|B_LEAD|同上|source/native/B_LEAD|検証済みモデルの方向・期限|
|C_REVERSAL|同上|source/native/C_REVERSAL|H1過熱、M15確認|
|D_CARRY|同上、manual_swap.cash|source/native/D_CARRY|仮想正キャリー・費用ストレス|
|E_ROLLOVER|同上、rollover_strategy|source/native/E_ROLLOVER|長のみ、名目時間窓、費用、決済|
|F_PULLBACK|同上、pullback_strategy.signal|source/native/F_PULLBACK|旧閉足指標・先行反発条件|
|G_FUND|disagreement_research.hypothesis/candidate、profit_trailing|source/native/G_FUND|4h、固有期限なし比較・仮説出口|
|H_TECH|disagreement_research.hypothesis/candidate|source/native/H_TECH|1h技術|
|I_HORIZON|同上|source/native/I_HORIZON|短期逆行と回復|
|J_DIVERGENCE|同上|source/native/J_DIVERGENCE|先行記録との乖離縮小|
|K_PROPAGATION|同上|source/native/K_PROPAGATION|先行モデル・更新代理|
|L_ADAPTIVE|同上、selection|source/native/L_ADAPTIVE|30学習・20共通時点ホールドアウト純粋ゲート|

補足: execution_plan.research_plan/_size_plan、settlement_audit.settlement_scenario、demo_rank.scenario、quality_phase2の純粋関数を移植。profit_trailingの未時限・仮説出口とdisagreement PRE、exit_research_v2 PARTIALの半量評価を研究専用経路へ。旧EA・注文コード・旧DBアクセスの移植はしない。入力側の閉足時刻/根拠/取得時刻を厳格化したため、旧観測と無条件で同一になることは主張しない。L_ADAPTIVEには新たに前向き証跡を渡さなければ選択しない。合成入力の候補式試験は12戦略全て通過、旧実測データでの完全同等性は未検証。旧固有出口・ロットの純粋計算と共通mesh bp比較は別の評価対象。

動的系譜: lineageは旧mesh_modulesの実キーとmesh_events.sourcesの実出現・判定を照合し、旧mv_candidatesとnextgen.rulesの全IDを旧閲覧区分と突合する。旧read_sourcesのrecorded/、source/{universe,relative_volume,edge,exit_v2,independent,unified,forecast,rrl}/をそのまま保持し、未知接頭辞も破棄しない。追加で245表のうちstrategy/book/rule/module/family/variant列の実値グループを口座区分別に保存。列をまたぐ件数は重複を含む、独立戦略数とはしない。アーカイブに存在したIDをそのまま新実行能力とは扱わない。新規実装のsource/native/は旧登録と別。派生戦略生成の全数学、旧個別成績の再実行、実AI供給、バックテストはまだ未完。

## v0.3.0 派生系譜の配置照合
参照元は multiscale_pullback.py、pullback_ai_anchor.py、pullback_role_matrix.py、market_mood.py、pullback_risk_comparison.py、risk_experiment.py、frequency_research.py、frequency_focus.py、volume_research.py、relative_volume.py、independent_strategies.py、nextgen_research.py、nextgen_models.py、market_universe.py、edge_signals.py、new_mechanisms.py。各純粋関数の由来をモジュール冒頭に残した。DB、旧アカウント、実測識別子を公的リポジトリに転載しない。ローカルレジストリへの配置は実行許可と別。
- 過去の候補/ルール/方向IDをハッシュ照合し、候補構成やルール定義が同じでも口座別登録履歴は保持。
- 旧リスク緩和は仮説比較としてのみ移植し、共有メッシュへの新規参加を明示拒否。
- 旧式を使うが現行の時点/費用/証拠契約によりより狭い条件で欠測を返す場合がある。旧の固有出口・実験予約・外部データ採取・評価方法完全同等性を保証しない。
- 旧edgeの既存候補由来/費用・逆方向・見送り対照、exit_v2固有経路、判定式が特定できないIDを未移植で保存。旧判定の保存値を新しく計算した実績に見せない。
- 再照会した旧ドラフト #14/#16/#28/#29 は引き続き開いている。#16 Dot のDFX-001等の研究文献は固定基線に収録済み。後続差分を上書きせず、無料AI比較実接続・独立研究の時点証拠等の未実装内容は次工程で継承する。新リポジトリに未マージPRなし（照会時点）。

- v0.4.0: 旧保全記録の判定式一致と選択の有効性は別の証拠。旧の固定比較対照は記録済み受理経路と登録/引退・結果既知時点だけを使い、前向き台帳に合算しない。最新サイクルの入力欠測を明示し、旧成績を現行候補の適格性に移植しない。

## 連続保有における出口の照合

固定 e1fd145 の検証済み参照コピーを再照合。名称の違いだけで重複するものは同じ数式を使う。新しい研究用経路は fxiii/exit_book.py に集約した。

|旧資料|採用先と差分|
|---|---|
|profit_trailing、disagreement_research|TP-00、TR各幅、床付き、PRE各方式、ファンダメンタル・ムード8条件。NO-TIMEは同じ追随式に統合。TIMEDの鮮度条件を維持し期限を除去|
|mesh_research|保有判断HOLDS、EXITSの全名称を受付。KEEPとTIMEは保護のみ。NATIVEと長期版は元の式に対応付け。24時間の観測上限なし|
|exit_research_v2、independent_strategies|V2各条件。期限に依存した停滞の観測窓は旧上限30分に固定。mixedの時間決済を除去。独立戦略の根拠失効・追随は同型のV2に統合|
|edge_study|RULE・HALF・RANDOM_RULEは記録された線・目標・失効条件で判定。TRAILはV2/TRAIL。反対方向、遅延・無作為の入口対照と出口を区別|
|market_universe、relative_volume、unified_portfolio|根拠・目標・追随、30bpと25bpの保護、40bpからの15bp戻し。出来高根拠は記録が必要|
|research_completion、research_v5、opportunity_research|固定・建値・追随・狭幅・広幅、対称ATR障壁|
|rollover_strategy、rrl_research|スプレッド回復と縮小判断。持越しタイムアウトは廃止、RRLはロット単位に切り下げ。実測入力がなければ留保|

保護を持たない旧対照にも研究口座側の損失制約を加える。旧気配列の再現とMT4価格足での研究を区別する。個別の旧情報源・学習器の再構成、時間指定だけの退出、操作による手動決済、実口座の操作は対象外。

## v0.5.21 第1階層
Fx_II 固定 e1fd145 の news、fundamental、multi_engine、multi_ai、monitor、indicators、quality_phase2、economic_calendar、ai_quality を照合。公式優先、時刻と出所、イベント判定、予測時間、反証と指標変化を採用。4ペア別の一括回答を9通貨の同時評価とペア別再評価に分離。既存の呼出間隔と予算を共用するため、開場前の専用API予約と独自課金は移植しない。既存のMT4読取範囲に限定し、MN1、口座情報・建玉、外部指数や未検証の換算値を補作しない。Dot #1の独立検証・費用・母数への留保を維持。

## 2027-01-01 通知の移植
固定e1fd145のnotification_policy、notification_environment、gmail_notify、gmail_heartbeat、line_notify、mail_detailsと通知仕様を参照。ユーザー設定、Gmail主体、確認済み建玉限定のLINE、警告優先、ダイジェスト、稼働連絡、受理不明の記録を採用。旧DB、認証値のコピー、旧プロセス、既存EAの発注経路は使用しない。観測から切り離し、Fxiiiの研究進捗通知を追加。非発注段階につき実建玉入力・発注異常の接続なし。LINEの不明時再送と手動テスト送信は重複・誤送信を避けるため移植せず、個別約定値や自由記述は通知対象外。
