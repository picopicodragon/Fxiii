"use strict";
const $=id=>document.getElementById(id), csrf=document.querySelector('meta[name="csrf-token"]').content;
let state=null, initialized=false;
function options(el,values,selected){el.replaceChildren(...values.map(([value,label])=>{const o=document.createElement("option");o.value=value;o.textContent=label;return o}));if(values.some(x=>x[0]===selected))el.value=selected;}
function table(el,heads,rows){const head=el.createTHead();head.replaceChildren();const tr=head.insertRow();heads.forEach(x=>{const c=document.createElement("th");c.textContent=x;tr.append(c)});const old=el.tBodies[0];if(old)old.remove();const body=el.createTBody();rows.forEach(r=>{const tr=body.insertRow();r.forEach(v=>{const c=tr.insertCell();if(v&&typeof v==="object"){c.textContent=v.text;c.className=v.className||""}else c.textContent=v??"—"})});}
const number=v=>Number.isFinite(v)?v.toLocaleString("ja-JP",{maximumFractionDigits:3}):"—";
function source(){return $("scope").value==="archive"&&state.archive?{catalog:state.archive.catalog,candidates:state.archive.legacy_candidates,rankings:state.archive.legacy_rankings,history:state.archive.legacy_history}:{catalog:state.catalog,candidates:state.research.candidates,rankings:state.research.rankings,history:state.research.history};}
function setupAxes(){const arch=$("scope").value==="archive"?state.archive:null;$("archive-status").textContent=arch?(arch.partition||"旧監査")+ " / 旧記録のみ・新規研究に合算しない"+(arch.dirty_days?" / 未集計 "+arch.dirty_days+"日・ランキング保留":""):"";const cat=source().catalog,axes=Object.entries(cat).map(([k,v])=>[k,v.label]);options($("rowaxis"),axes,$("rowaxis").value||"direction");options($("colaxis"),axes,$("colaxis").value||"entry");if($("rowaxis").value===$("colaxis").value)$("colaxis").value=axes.find(x=>x[0]!==$("rowaxis").value)[0];const old=Object.fromEntries([...$("fixed").querySelectorAll("select")].map(e=>[e.name,e.value]));$("fixed").replaceChildren();for(const [key,v] of Object.entries(cat)){if(key===$("rowaxis").value||key===$("colaxis").value)continue;const label=document.createElement("label"),sel=document.createElement("select");label.textContent=v.label;sel.name=key;options(sel,v.options.map(x=>[x,x]),old[key]);sel.onchange=renderMatrix;label.append(sel);$("fixed").append(label)}renderMatrix();}
function renderMatrix(){const s=source(),a=$("rowaxis").value,b=$("colaxis").value;if(a===b)return;const fixed=Object.fromEntries([...$("fixed").querySelectorAll("select")].map(e=>[e.name,e.value])),off=Math.max(0,Number($("offset").value)||0);const rows=s.catalog[a].options.slice(off,off+12),cols=s.catalog[b].options.slice(Math.max(0,Number($("coloffset").value)||0),Math.max(0,Number($("coloffset").value)||0)+12);const data=rows.map(x=>[x,...cols.map(y=>{const matches=s.candidates.filter(c=>c.config&&c.config[a]===x&&c.config[b]===y&&Object.entries(fixed).every(([k,v])=>c.config[k]===v));const n=matches.reduce((n,c)=>n+(c.closed||0),0);const vals=matches.filter(c=>Number.isFinite(c.policy_stress2)&&c.matched>0);const weight=vals.reduce((a,c)=>a+c.matched,0);if($("matrixmetric").value==="stress2"&&weight){const ev=vals.reduce((a,c)=>a+c.policy_stress2*c.matched,0)/weight;return {text:number(ev),className:ev>=0?"observed":"negative"}}return {text:$("matrixmetric").value==="closed"&&n?number(n):matches.length?"登録":"—",className:$("matrixmetric").value==="closed"&&n?"observed":matches.length?"registered":"empty"}})]);table($("matrix"),[s.catalog[a].label,...cols],data);}
function renderRank(){const s=source(),metric=$("rank").value,ids=(s.rankings[metric]||[]).slice(0,Math.min(25,Math.max(1,Number($("topcount").value)||8))),map=new Map(s.candidates.map(c=>[c.id,c]));const field={policy:"policy_stress2",executed:"trade_stress2",veto:"veto_net",nominal_carry:"carry"}[metric];table($("ranking"),["順位","構成ID","方向","入口","出口","済","選択指標","価格","費用","名目carry","状態"],ids.map((id,i)=>{const c=map.get(id)||{};return [i+1,id,c.config?.direction,c.config?.entry,c.config?.exit,number(c.closed),number(c[field]),number(c.mid),number(c.cost),number(c.carry),c.state]}));renderGraph(s.history||[],ids,field);}
function renderGraph(history,ids,field){
 const canvas=$("rankgraph"),ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
 ctx.clearRect(0,0,w,h);ctx.font="12px system-ui";ctx.fillStyle="#65756e";
 const series=ids.map(id=>({id,values:history.filter(x=>x.id===id).map(x=>({at:x.at,value:(x.data||x)[field]})).filter(x=>Number.isFinite(x.at)&&Number.isFinite(x.value)).sort((a,b)=>a.at-b.at)}));
 const points=series.flatMap(x=>x.values);if(!points.length){ctx.fillText("実測記録なし",30,35);$("historynote").textContent="未評価を0で補完しません。";return;}
 const x0=Math.min(...points.map(x=>x.at)),x1=Math.max(...points.map(x=>x.at)),y0=Math.min(0,...points.map(x=>x.value)),y1=Math.max(0,...points.map(x=>x.value)),left=55,right=20,top=15,bottom=33;
 const X=x=>left+(x-x0)/(x1-x0||1)*(w-left-right),Y=y=>top+(y1-y)/(y1-y0||1)*(h-top-bottom);
 ctx.strokeStyle="#d7e0da";ctx.beginPath();ctx.moveTo(left,Y(0));ctx.lineTo(w-right,Y(0));ctx.stroke();ctx.fillText(number(y1),5,top+10);ctx.fillText(number(y0),5,h-bottom);ctx.fillText(new Date(x0*1000).toISOString().slice(0,10),left,h-8);ctx.fillText(new Date(x1*1000).toISOString().slice(0,10),w-100,h-8);
 const colors=["#20695b","#b64a43","#4c6a8f","#8d7328","#764c78","#247f94","#827a68","#bc784d"];
 series.forEach((s,i)=>{ctx.strokeStyle=colors[i%colors.length];ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();s.values.forEach((p,j)=>{if(!j)ctx.moveTo(X(p.at),Y(p.value));else ctx.lineTo(X(p.at),Y(p.value))});ctx.stroke();s.values.forEach(p=>{ctx.beginPath();ctx.arc(X(p.at),Y(p.value),2.5,0,Math.PI*2);ctx.fill()})});
 $("historynote").textContent=series.map((s,i)=>"順位"+(i+1)+" "+s.id.slice(0,8)+" ("+s.values.length+"点)").join(" / ")+" · 既知の観測点のみ";
}
function setupSettings(){const el=$("modelsettings");el.replaceChildren();for(const [layer,s] of Object.entries(state.settings)){const m=document.createElement("label"),model=document.createElement("input");m.textContent=layer+" モデル";model.name=layer+"_model";model.value=s.model;m.append(model);const t=document.createElement("label"),interval=document.createElement("input");t.textContent=layer+" 周期（秒）";interval.name=layer+"_interval";interval.type="number";interval.min="60";interval.value=s.interval_seconds;t.append(interval);el.append(m,t)}}
function renderCurrency(data){
 const frames=data?.frames || {};
 const names=["M15","H1","H4"];
 const currencies=["EUR","GBP","AUD","NZD","USD","CAD","CHF","MXN","JPY"];
 const score=c=>frames.H1?.scores[c] ?? -Infinity;
 $("currency-state").textContent=data?.state==="observed"
   ? "配信対象 "+data.listed+" / 36組 · 気配取得 "+data.ready+"組"
   : data?.state==="closed" ? "休場" : "更新待ち";
 table($("strength"),["通貨","15分足 × 4","1時間足 × 12","4時間足 × 6"],
   currencies.sort((a,b)=>score(b)-score(a)).map(c=>[c,...names.map(f=>{
     const value=frames[f]?.scores[c];
     return Number.isFinite(value) ? number(value)+" ("+frames[f].counts[c]+")" : "—";
   })]));
 const labels={ready:"気配取得",unlisted:"配信対象外",unavailable:"欠測"};
 table($("pairs"),["ペア","状態","15分足","1時間足","4時間足"],
   Object.entries(data?.health || {}).map(([s,state])=>[s,labels[state],
      ...names.map(f=>number(frames[f]?.independent[s]))]));
 const t=data?.trials;
 $("currency-trials").textContent=t
   ? "1時間後の仮想成績 · スプレッド込み平均 "+number(t.mean_bp)+" bp · 確定 "+t.settled+" / "+t.total+"件 · 期限切れ "+t.missing+"件"
   : "";
}
function renderDiscovery(d){
 const families={threshold:"閾値",leader:"先行・遅行",formula:"生成指標",anomaly:"異常値",
   reverse:"結果からの逆引き",combination:"複合条件",ai:"AI提案"};
 const stages={holdout:"独立検証待ち",forward:"前向き評価待ち",research_candidate:"研究候補",
   rejected_holdout:"独立検証不通過",rejected_forward:"前向き不通過",screened:"探索のみ"};
 const answers={ADD_LOW_SPREAD:"低スプレッド条件",ADD_MOMENTUM:"順張り条件",ADD_REVERSAL:"逆張り条件",
   FLIP_SIDE:"方向反転",COST:"費用への弱さ",SMALL_SAMPLE:"標本不足",SINGLE_DAY:"日数不足",SELECTION_BIAS:"選択バイアス",PASS:"保留"};
 $("discovery-state").textContent=({waiting:"入力待ち",collecting:"収集中",research:"研究中",error:"集計異常"})[d?.state]||"更新待ち";
 $("discovery-counts").textContent=d ? "候補なし "+number(d.counts?.empty||0)+"件 ／ 市場観測 "+number(d.counts?.panel||0)+
   "件 ／ 直近の探索 "+number(d.trials||0)+"式 ／ 累計 "+Object.entries(d.status||{}).map(([k,v])=>stages[k]+" "+v).join("・") : "";
 table($("discovery-rules"),["探索","対象","保有","方向","条件","件数","日数","通常","費用2倍","費用3倍","段階"],
   (d?.choices||[]).map(({rule:r,stats:s,status})=>[families[r.family],r.group[1]+(r.group[0]==="empty"?" 候補なし":" 市場"),
    r.group[2]/60+"分",r.side?"売":"買",r.tests.map(([name,t,sign])=>name+(sign>0?" > ":" < ")+number(t)).join(" かつ "),
    s.n,s.days,number(s.net),number(s.stress2),number(s.stress3),stages[status]]));
 table($("discovery-ai"),["サービス","役割","回答","検証"],(d?.reviews||[]).map(r=>[
   r.provider,r.role==="propose"?"仮説生成":"反証",answers[r.answer]||r.status,
   r.counterevidence==null?"—":r.counterevidence?"懸念を確認":"該当なし"]));
}
function renderSkips(){
 const live=state.forward;
 const notify=state.notifications;
 const notificationLabels={forward:"Gmail 観測",research:"Gmail 研究",positions:"LINE 確認済み建玉"};
 const delivery={accepted:"受理",unknown:"結果不明",failed:"失敗",temporary:"一時停止",blocked:"送信保留",quota:"上限",wrong_bot:"送信元不一致"};
 const channels=(notify?.enabled || []).map(k=>notificationLabels[k]).filter(Boolean);
 const noticeView=$("notifications");
 if (noticeView) noticeView.textContent=!notify || notify.unavailable ? "通知状態の取得待ち" : !channels.length ? "通知無効" :
   ["通知 "+channels.join("・"), Date.now()/1000-(notify.worker_at||0)<180 ? "監視中" : "監視更新待ち",
    ...Object.entries(notify.last||{}).filter(([,r])=>r).map(([k,r])=>
      (k==="mail"?"Gmail":"LINE")+" "+(delivery[r.status]||"未確認")+" "+new Date(r.sent*1000).toLocaleString("ja-JP")),
    "待機 "+(notify.events?.pending||0), "結果不明 "+(notify.events?.unknown||0),
    (notify.errors||[]).length?"読取エラー":""].filter(Boolean).join(" ／ ");
 const scan=live?.mesh_search;
 const phases={waiting:"経路の蓄積待ち",error:"探索停止",search:"広域探索中",tracking:"前向き検証待ち・集計中"};
 $("search-counts").textContent=scan ? [phases[scan.state], "探索 "+number(scan.screened),
   "約定あり・被覆条件通過 "+number(scan.usable),"再評価 "+number(scan.replayed),
   "観測結果別 "+number(scan.distinct),"固定登録 "+number(scan.locked)].join(" ／ ") : "更新待ち";
 const verdicts={passed:"通過",insufficient_power:"検定に必要な日数不足",not_confirmed:"未確認"};
 $("search-checks").textContent=scan?.start ? "登録群 "+scan.run+" ／ 検証開始 "+new Date(scan.start*86400000).toISOString().slice(0,10)+
   " UTC ／ 56日間を2回 ／ 各期間の符号検定に最低 "+scan.required+" 観測日。 "+
   scan.checks.map(c=>"第"+c.run+"群・期間"+(c.phase+1)+" "+verdicts[c.verdict]+" "+c.n+"件").join(" ／ ") : "";
 table($("search-top"),["売買原理","対象","環境","見送り","入口","保有","出口","配分","併用","スコア"],
   (scan?.top||[]).map(({config:c,score})=>[c.direction,c.symbol,c.regime,c.veto,c.entry,c.hold,c.exit,c.risk,c.portfolio,number(score)]));
 const study=live && Date.now()/1000-live.at<90 ? live.abstention : null;
 const volume=live && Date.now()/1000-live.at<90 ? live.tick_volume : null;
 const pairs=volume?.eligible||[];
 $("volume-state").textContent=pairs.length ? "観測可能 "+pairs.length+" ペア ／ 補助観測 "+number(live.sampling?.quotes)+" 件（起動後）" : "観測待ち";
 $("volume-pairs").textContent=pairs.map(s=>s+" "+number(volume.activity?.[s])+"倍").join(" ／ ");
 const basisNames={raw:"未調整",seasonal:"季節調整",price:"価格のみ",missing:"欠測",direct:"出来高"};
 table($("volume-trials"),["仮説","足","区分","判定","件数","決済","欠測","平均bp","費用2倍bp"],
   (volume?.trials||[]).map(r=>[r.book,r.frame,basisNames[r.basis],r.accepted==null?"不明":r.accepted?"通過":"見送り",
      r.n,r.settled,r.missing,number(r.bp),number(r.stress_bp)]));
 const cohort=$("skip-cohort").value;
 const horizon=Number($("skip-horizon").value);
 const names={layer2_ai_disabled:"第2層無効",layer2_not_scheduled:"第2層判定待ち",layer_input_invalid:"判断資料の不備",model_abstained:"AI見送り",interval_wait:"判定周期待ち",layer1_ai_disabled:"第1層無効の記録",
   layer1_not_scheduled:"今回の対象外",outlook_uncertain:"相場判断不確実",decision_failed:"判断エラー",
   layer1_failed_or_stale:"第1層失敗・期限切れ",market_observation_unavailable:"市場観測なし",
   no_contextually_qualified_candidate:"適格候補なし",provider_paused:"AI接続休止",emergency_stop:"緊急停止",
   market_closed:"休場",layer2_ai_disabled:"第2層無効"};
 const label=r=>names[r.reason] || r.reason;
 const selected=r=>r.cohort===cohort;
 const groups=(study?.groups || []).filter(selected);
 const sum=k=>groups.reduce((n,g)=>n+g[k],0);
 $("skip-status").textContent=study?.error ? "集計処理を確認してください" : !study ? "更新待ち" :
   "見送り・対象外 "+sum("total")+"件 ／ 候補あり "+sum("with_options")+"件 ／ 観測IDなし "+sum("unobserved")+"件";
 table($("skip-options"),["理由","候補あり","確定","待機","欠測","回避損失","逸失利益","見送り価値","費用2倍時の価値"],
   (study?.candidates || []).filter(selected).map(r=>[label(r),r.total,r.complete,r.pending,r.missing,
     number(r.avoided),number(r.missed),number(r.net==null?null:-r.net),number(r.stress==null?null:-r.stress)]));
 table($("skip-paths"),["理由","全件","確定","待機","欠測","買い","売り","買い・幅2倍","売り・幅2倍"],
   groups.map(g=>{
     const r=study.paths.find(p=>selected(p)&&p.reason===g.reason&&p.horizon===horizon);
     return [label(g),g.total,r?.filled,r?.pending,r?.missing,number(r?.buy),number(r?.sell),
       number(r?.buy_stress),number(r?.sell_stress)];
   }));
 $("skip-context").hidden=cohort!=="forward";
 const tags={wide:"スプレッド超過",missing_h1:"1時間足不足",no_strength:"独立強度なし",available:"強度あり"};
 table($("skip-tags"),["理由","観測条件","全件","確定","買い","売り","強度に順行"],
   (study?.conditions || []).map(r=>[label(r),tags[r.tag],r.total,r.filled,number(r.buy),number(r.sell),number(r.aligned)]));
}
$("skip-cohort").onchange=renderSkips;
$("skip-horizon").onchange=renderSkips;
function renderSelection(j){
 const replay=state.three_layer;
 const link=state.forward?.research_link;
 const phases={late:"次の正時待ち",recorded:"観測中",incomplete:"気配不足",holiday:"休場",weekend:"週末"};
 $("research-link").textContent=link?.at && Date.now()/1000-link.at<180
   ? ["研究連携（非発注）",phases[link.state]||link.state,"過去検証通過 "+link.lab,
      "比較成立 "+link.paired,"欠測 "+link.missing,"次回探索用仮説 "+link.hypotheses,
      "AI参考 "+link.context.length].join(" / ")
   : "研究連携の更新待ち";
 $("replay-period").textContent=replay ? replay.period+" / "+replay.counts.hours+" 時点・147構成のうち事前指定例" : "集計待ち";
 const names=[{none:"買い固定",consensus:"一致",trend:"順張り"},
  {regime:"局面別",strength:"値動き順",fixed:"ドル円限定",random:"無作為",pass:"見送り"},
  {fixed:"固定",risk:"損失幅連動",adaptive:"強度・損失連動"}];
 table($("replay-grid"),["旧定量方式","第2層","配分","約定","欠測","概算円","費用3倍 円","最大DD %","最大倍率"],
   Object.entries(replay?.rows || {}).map(([key,v])=>[
    ...key.split("/").map((x,i)=>names[i][x]||x),v.counts.filled||0,v.counts.missing||0,
    number(v.modeled_jpy),number(v.stress3_jpy),number(v.max_drawdown*100),number(v.peak_leverage)]));
 renderSkips();
 const forward = state.forward;
 const fresh = forward && Date.now()/1000 - forward.at < 90;
 renderCurrency(fresh ? forward.currency : null);
 renderDiscovery(fresh ? forward.discovery : null);
 const roleNames = {L1:"第1層", L2:"第2層", comparison:"独立比較"};
 const roles = Object.entries(forward?.roles || {}).map(([role, config]) =>
   [roleNames[role], config.model, number(config.monthly_jpy), number(config.daily_jpy),
    config.failure || (fresh ? "稼働" : "更新待ち")]);
 table($("ai-roles"), ["処理","モデル","月額枠（円）","日額枠（円）","状態"], roles);
 $("forward").textContent = fresh
   ? [forward.failures ? "観測異常" : "非発注観測中", forward.cycles+" 周期",
      "直近の新規気配 "+number(forward.quotes_recorded), forward.model || "AI無効",
      forward.ai_failure || ""].join(" / ")
   : "連続観測の更新なし";
 const result = state.selection_evaluation?.decisions?.[0];
 const current = result && result.decision_id === j.latest_l2?.id;
 $("independent").textContent = current && result.independent
   ? result.model+" と "+result.independent.model+" の判断は"+(result.independent.agreed ? "一致" : "不一致")
   : "";
 const rows = [];
 if (current) {
   for (const option of j.latest_l2_review?.payload.options || []) {
     const id = option.option_id;
     const path = result.results[id];
     if (!path) continue;
     const group = result.comparisons.find(group => group.ids.includes(id));
     rows.push([option.candidate_id, option.side, id === result.selected ? "採用" : "非採用",
       path.status, number(path.ev), number(path.with_carry_bp),
       number(group?.delta_vs_option_bp?.[id]), number(group?.avoided_bp), number(group?.missed_bp)]);
   }
 }
 $("evaluation-state").textContent = current
   ? "価格損益は費用控除後。回避額と機会損失は明示見送り時の比較組平均。未確定・比較対象外は —。"
   : "照合できる確定AI判断はありません。";
 table($("evaluation-options"), ["候補", "方向", "判断", "経路", "価格純損益", "名目キャリー込",
   "判断との差（判断 − 候補）", "損失回避", "機会損失"], rows);
 const d=j.latest_l2?.payload,r=j.latest_l2_review?.payload;
 const comparisons=new Map((d?.comparisons||[]).map(x=>[x.option_id,x.reason]));
 const when=j.latest_l2?new Date(j.latest_l2.at*1000).toLocaleString("ja-JP"):"";
 $("selection-summary").textContent=d?[when,d.symbol||"全体",d.status==="hypothetical_selection"?"仮想採用":"取引しない",d.reason,d.model||"AI未呼出",d.option_id||""].join(" / "):"未判定";
 const a=d?.assessment;
 $("selection-outlook").textContent=a?["第2層",a.regime,a.direction,"材料 "+a.fundamental.direction,"定量 "+a.technical.direction,"材料重視度 "+a.macro_weight,a.weight_reason,a.conflict,a.lag,a.invalidation,a.exit_plan].join(" / "):
   r?.outlook?["旧判定",r.outlook.regime,r.outlook.direction,r.outlook.reason].join(" / "):"統合判断なし";
 table($("selection-options"),["候補・方向原理","売買/分","状態","全体 決済","局面 決済/日","局面 費用2倍EV","局面 費用3倍EV","下限/カバー率","気配費用 bp","比較理由"],(r?.options||[]).map(o=>{
   const l=o.contextual_validation||{},g=o.global_validation||{};
   return [o.candidate_id+" / "+o.source,o.side+" / "+number(o.horizon_seconds/60),o.option_id===d?.option_id?"仮想採用":o.status,number(g.closed),number(l.closed)+" / "+number(l.days),number(l.policy_stress2),number(l.policy_stress3),number(l.lcb)+" / "+number(Number.isFinite(l.coverage)?100*l.coverage:null)+"%",number(o.spread_bp),comparisons.get(o.option_id)||o.explanation];
 }));
 const exclusions={};for(const e of r?.exclusions||[])exclusions[e.reason]=(exclusions[e.reason]||0)+1;
 $("selection-exclusions").textContent=r?Object.entries(exclusions).map(([k,v])=>k+" "+v+"件").join(" / ")||"比較除外なし":"対応する候補比較なし";
}
async function refresh(){try{const prevPartition=$("partition").value;const res=await fetch("/api/overview"+(prevPartition?"?partition="+encodeURIComponent(prevPartition):""),{cache:"no-store"});if(!res.ok)throw Error();state=await res.json();renderSelection(state.journal);const dr=state.derived_registry; $("derived-status").textContent=dr?("旧登録 "+number(dr.modules)+"件 / 固有ルール "+number(dr.unique_rules)+"件 / 未移植 "+number(dr.module_states.pending||0)+"件 / リスク比較 "+number(dr.isolated_risk_modules)+"件 / 新規判断 "+number(state.research.derived_evaluations)+"件"):"系譜レジストリ未指定";table($("derived-families"),["系統","式移植","旧候補証拠が必要","既存接続","未移植"],Object.entries(dr?.families||{}).map(([k,v])=>[k,number(v.formula||0),number(v.formula_needs_incumbent||0),number((v.existing_mesh||0)+(v.existing_native||0)),number(v.pending||0)]));const parts=state.archive_partitions||[];options($("partition"),parts.map(p=>[p.partition,p.partition+" / "+number(p.mesh_counts.events)+"件"]),state.archive?.partition||prevPartition);$("partition").disabled=parts.length<2;$("archive-stats").textContent=state.archive?("選択中の旧区分: "+(state.archive.partition||"旧監査")+" / 観測 "+number(state.archive.mesh_counts.events)+" / 決済 "+number(state.archive.mesh_counts.closed)+" / 欠測 "+number(state.archive.mesh_counts.missing)+" / 方向 "+number(state.archive.mesh_counts.source_modules)+" / ルール "+number(state.archive.rule_count)):"";$("connection").textContent="ローカル接続 / 発注無効";$("events").textContent=number(state.research.events);$("backlog").textContent="未集計日 "+state.research.dirty_days;$("risk").textContent=state.journal.emergency?"停止ラッチ":"未接続";$("l3").textContent=state.research.candidates.length+" 構成登録（旧対照含む） / 旧12方式の新規判断 "+number(state.research.native_evaluations)+"件";for(const [id,layer] of [["l1","L1"],["l2","L2"]]){const d=state.journal.decisions.find(x=>x.layer===layer);if(d)$(id).textContent=d.payload.reason;}$("issues").textContent="MT4全口座リスク未確認。市場観測のみ、新規注文はできません。";$("budget-status").textContent="API概算 / "+(state.budget?.month_jst||"")+" 月額上限 ¥"+number(state.budget?.monthly_jpy)+" / 確認済概算 ¥"+number(state.budget?.estimated_known_jpy)+"・費用未確定の予約 ¥"+number(state.budget?.reserved_unknown_jpy);table($("budget-usage"),["層","処理","モデル","呼出予約","入力","出力","概算JPY","未確定予約JPY"],(state.budget?.usage||[]).map(x=>[x.layer,x.operation,x.model,x.calls,number(x.input_tokens),number(x.output_tokens),number(x.estimated_jpy),number(x.reserved_unknown_jpy)]));table($("usage"),["層","処理","モデル","呼出","入力","出力","概算JPY","費用不明"],state.journal.usage.map(x=>[x.layer,x.operation,x.model,x.calls,number(x.input_tokens),number(x.output_tokens),number(x.estimated_jpy),x.unknown_cost]));table($("mapping"),["旧戦略","方向軸配置","内容","原本同等性"],state.legacy_mapping.map(x=>[x.old,x.direction+" → "+x.native_source,x.meaning,(state.archive?.source_map?.find(m=>m.old===x.old)?.observed_module?"旧観測あり・":"旧観測未確認・")+"計算移植 / 実測照合待ち"]));$("scope").options[1].disabled=!state.archive;if(!initialized){setupAxes();setupSettings();initialized=true;}else renderMatrix();renderRank();}catch(e){$("connection").textContent="取得エラー";$("issues").textContent="取得エラー。発注無効。";}}
$("scope").onchange=()=>{setupAxes();renderRank()};$("partition").onchange=async()=>{initialized=false;await refresh();};$("rank").onchange=renderRank;$("rowaxis").onchange=setupAxes;$("colaxis").onchange=setupAxes;$("offset").oninput=renderMatrix;$("coloffset").oninput=renderMatrix;$("matrixmetric").onchange=renderMatrix;$("topcount").oninput=renderRank;
async function post(url,body){return fetch(url,{method:"POST",headers:{"X-Fxiii-CSRF":csrf,"Content-Type":"application/json"},body:JSON.stringify(body)});}
$("stop").onclick=async()=>{try{const r=await post("/api/emergency-stop",{});if(!r.ok)throw Error();await refresh()}catch(e){$("issues").textContent="緊急停止要求の確認失敗。発注機能は未実装。"}};
$("settings").onsubmit=async e=>{e.preventDefault();const f=new FormData(e.target),d={};for(const k of ["L1","L2","L3"])d[k]={model:f.get(k+"_model"),interval_seconds:Number(f.get(k+"_interval")),enabled:false};try{const r=await post("/api/settings",d);if(!r.ok)throw Error();$("issues").textContent="ローカル設定保存済み。API無効。"}catch(e){$("issues").textContent="設定保存失敗。"}};
refresh();setInterval(refresh,10000);
