"""メッシュ構成ID・旧戦略系譜。旧観測の取り込みは研究専用。"""
from hashlib import sha256
from .mesh import core
from .journal import canonical
from .contracts import require
import json
from pathlib import Path

def validate_config(config, dynamic=()):
    require(isinstance(config,dict) and set(config)==set(core.LAYERS),"ten_axes_required")
    for axis,(_,options) in core.LAYERS.items():
        valid=set(options)
        if axis=="direction": valid.update((*dynamic,*core.NATIVE_SOURCES))
        require(isinstance(config[axis],str) and config[axis] in valid,"unknown_axis_value:"+axis)
    return dict(config)

def config_id(config,dynamic=()):
    return sha256(canonical(validate_config(config,dynamic)).encode()).hexdigest()

NATIVE_MAPPING={
 "A_TREND":"AI＋H1/H4 EMA方向整合",
 "B_LEAD":"検証済み先行予測",
 "C_REVERSAL":"H1過熱＋M15反転確認",
 "D_CARRY":"静穏局面・日次キャリー",
 "E_ROLLOVER":"ロールオーバー特有条件",
 "F_PULLBACK":"多時間軸押し戻り",
 "G_FUND":"4hファンダメンタル／期限なし派生",
 "H_TECH":"1hテクニカル判断",
 "I_HORIZON":"1h逆行・4h回復",
 "J_DIVERGENCE":"同期限AI乖離収縮",
 "K_PROPAGATION":"先行モデル・fund更新代理",
 "L_ADAPTIVE":"独立検証済み局面別選択"
}
def native_mapping():
    return [{"old":book,"direction":"recorded/"+book,"meaning":meaning,
             "state":"native_formula_implemented","native_source":"source/native/"+book,"native_exit_risk_parity":False}
            for book,meaning in NATIVE_MAPPING.items()]

def catalog(*, archived=False):
    return {k:{"label":label,"options":list(values)+ (list(core.NATIVE_SOURCES) if k=="direction" and not archived else [])} for k,(label,values) in core.LAYERS.items()}
