"""The sole meeting point of independent public and market evidence."""
from dataclasses import dataclass
from .contracts import require, finite
from .ai_openai import S, OUTLOOK, object_schema
from .market_feed import evidence_id
from . import layer_three, timeframes, fundamentals as fund

POLICY = "timeframe-roles-1"
HORIZONS = ("15","60","240","1440","10080")
NUMBER = {"type":"number","minimum":0,"maximum":1}
DIRECTION = OUTLOOK["properties"]["direction"]
VIEW = object_schema({"direction":DIRECTION,"confidence":NUMBER})
ASSESSMENT = object_schema({
    "regime":OUTLOOK["properties"]["regime"], "direction":DIRECTION, "confidence":NUMBER,
    "fundamental":VIEW,"technical":VIEW,"macro_weight":NUMBER,
    "weight_reason":S,"conflict":S,"lag":S,"counterargument":S,"invalidation":S,
    "risk_flags":{"type":"array","items":S},"exit_plan":S,
    "center":{"type":"string","enum":[*timeframes.CENTERS,"UNKNOWN"]},
    "timing":{"type":"string","enum":["READY","WAIT","UNKNOWN"]},"center_reason":S,
    "horizons":object_schema({h:VIEW for h in HORIZONS})})
INSTRUCTIONS = """第2層だけが統合判断する。入力の材料directionは±1/0、nullは不明。出力のassessment直下・fundamental・technical・全horizonsそれぞれでdirectionがUNKNOWNなら必ず同じ階層のconfidenceを数値0にする。見送りの確信度を入れない。gapsは基軸通貨から決済通貨を引いた値。macro_featuresは共通の減衰後圧力とリスク。推定確率は未較正。第1層の両通貨の背景と第3層の定量状態を独立に読み、
fundamentalとtechnicalをペア方向で記録。macro_featuresがnull（資料不足・片脚不明・有効期間外）の場合はfundamental UNKNOWN。材料方向UNKNOWNは信頼度とmacro_weightを0。
片脚欠測、鮮度、矛盾、価格への織り込みと時間差を検討。macro_weightは局面ごとの相対的重視度で勝率ではない。
timeframesのstructureは確定終値変化の符号、nullは欠測。材料と構造からcenterを選びcenter_reasonに根拠。原則H4スイング、D1長期、H1日中も比較。W1は長期環境。M15は短期方向と時機に限定し二重加点しない。
timingのshort=M15、setup=M5、execution=M1、ticks=M15更新数変化。M5/M1は時機専用。下位3足だけで中心・総合方向・反転を決めない。調整と再開を区別。M15逆行で利益保護を検討、H1で縮小、H4以上で保有根拠を再評価。安全決済優先。
欠測中心を選ばない。選択には既知centerとtiming READYが必要。短期足全欠測ならtiming UNKNOWN。horizonsは分単位、UNKNOWNの信頼度は0。出来高は更新回数。
強弱は対象除外を優先。同源情報を重複加点しない。全signalsをresearchとoption_idで照合し、
費用、3倍ストレス、母数、劣化、代案、反証、撤回条件、保有と出口を評価。全候補を1回ずつ比較。
候補なし・根拠不足はoption_id=null。observation_idはobservation.idと完全一致。evidence_idsにはlayer_three.idと、layer_oneがあればそのidを必ずそのまま引用。
選択時は当該signal_evidence_idとvalidation_evidence_idも正確に引用。各理由は簡潔な日本語。仮想研究のみ。"""


@dataclass(frozen=True)
class Inputs:
    observation_id: str
    fundamental: dict | None
    quantitative: dict
    valid_until: float

    @property
    def evidence_ids(self):
        ids = (self.quantitative["id"],)
        return ids+(self.fundamental["id"],) if self.fundamental else ids

    def validate(self,obs,now):
        obs.validate(now)
        q = self.quantitative["facts"]
        require(all(x["closed"]<=obs.received for x in q["frames"].values())
                and all(x["origin"]<=x["issued"]<=obs.received and self.valid_until<=x["target"]
                        for x in q["timesfm"]), "unavailable_at_decision")
        require(obs.id==self.observation_id and obs.symbol==q["symbol"] and obs.received==q["at"]
                and evidence_id("L3",q)==self.quantitative["id"] and bool(q["frames"])
                and now<self.valid_until<=obs.origin+120,"invalid_quantitative_input")
        if self.fundamental:
            m = self.fundamental
            fund.validate(m,obs.symbol,obs.received)
            require(set(m["legs"])=={obs.symbol[:3],obs.symbol[3:]} and
                    m["at"]<=obs.received and self.valid_until<=m["valid_until"]<=m["at"]+7200,
                    "invalid_fundamental_input")

    def payload(self,obs,options,mode,now,events):
        features = fund.evaluate(self.fundamental,obs.symbol,obs.received)
        structure = self.quantitative["facts"]["timeframes"]["structure"]
        reference = timeframes.center(structure,features and features["pressure"],
                                      features and features["risk"])
        return dict(policy=POLICY,reference_center=reference,observation=dict(id=obs.id,symbol=obs.symbol,origin=obs.origin,
                    received=obs.received,bid=obs.bid,ask=obs.ask),as_of=now,mode=mode,
                    valid_until=self.valid_until,events=events,instructions=INSTRUCTIONS,
                    layer_one=self.fundamental,layer_three=self.quantitative,
                    macro_features=features,
                    **layer_three.strategies(options))


def join(obs,macro,quantitative):
    expiry = min([obs.origin+120]+([macro["valid_until"]] if macro else [])+
                 [r["target"] for r in quantitative["facts"]["timesfm"]])
    return Inputs(obs.id,macro,quantitative,expiry)


def schema(base):
    return object_schema({**base["properties"],"assessment":ASSESSMENT})


def validate(raw,inputs):
    a = raw["assessment"]
    require(set(a)==set(ASSESSMENT["properties"]) and set(a["horizons"])==set(HORIZONS)
            and a["regime"] in ASSESSMENT["properties"]["regime"]["enum"],"assessment_schema")
    for v in (a,a["fundamental"],a["technical"],*a["horizons"].values()):
        require(v["direction"] in DIRECTION["enum"] and finite(v["confidence"]) and 0<=v["confidence"]<=1
                and (v["direction"]!="UNKNOWN" or v["confidence"]==0),"invalid_view")
    frames = inputs.quantitative["facts"]["frames"]
    center, timing = a["center"], a["timing"]
    require(center=="UNKNOWN" or (center in timeframes.CENTERS and center in frames),
            "invalid_center")
    require(timing in ("READY","WAIT","UNKNOWN") and
            (timing=="UNKNOWN" or any(k in frames for k in ("M15","M5","M1"))),
            "invalid_timing")
    if raw["option_id"] is not None:
        require(center!="UNKNOWN" and timing=="READY","timing_not_ready")
    weight = a["macro_weight"]
    require(finite(weight) and 0<=weight<=1,"weight")
    facts=inputs.quantitative["facts"]
    if fund.evaluate(inputs.fundamental,facts["symbol"],facts["at"]) is None:
        require(a["fundamental"]["direction"]=="UNKNOWN" and weight==0,"fabricated_macro")
    if a["fundamental"]["direction"]=="UNKNOWN":
        require(weight==0,"unknown_macro_weight")
    def text(v):
        return isinstance(v,str) and 0<len(v.strip())<=800
    require(isinstance(a["risk_flags"],list) and all(text(x) for x in a["risk_flags"])
            and all(text(a[k]) for k in ("center_reason","weight_reason","conflict","lag","counterargument","invalidation","exit_plan")),
            "explanation")
    require(set(inputs.evidence_ids)<=set(raw["evidence_ids"]),"missing_layer_reference")
