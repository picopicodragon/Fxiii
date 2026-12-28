"""時点証拠を受け取る研究用判定。発注・承認・前向き実績の認定をしない。"""
from dataclasses import dataclass, asdict
import math
import statistics
from zoneinfo import ZoneInfoNotFoundError
from ..contracts import pair
from ..journal import canonical
from . import pullback as pb, anchor, role, mood, risk_arms, frequency, frequency_focus, volume, relative, independent, universe, edge, mechanisms, rules
from .registry import placement

@dataclass(frozen=True)
class Decision:
    source: str
    status: str
    reason: str
    side: str | None = None
    horizon_seconds: int | None = None
    score: float | None = None
    counterfactual: bool = False
    execution: bool = False
    research_only: bool = True

def require(ok, why):
    if not ok:raise ValueError(why)

def valid_origin(origin,now,seconds):
    return pb.num(origin) and 0<origin<=now and now-origin<=seconds

def frames_checked(frames,now):
    out={}
    for f,r in frames.items():
        if f not in pb.FRAMES or not isinstance(r,dict):continue
        bars=r.get('bars'); origin=r.get('origin'); sec=pb.FRAMES[f]
        if not valid_origin(origin,now,sec+180) or not isinstance(bars,list) or not bars:continue
        if not all(isinstance(b,dict) and pb.valid_bar(b) for b in bars):continue
        offset=r.get('offset_seconds', bars[-1]['t']+sec-origin)
        if offset not in (0,7200,10800) or bars[-1]['t']+sec-offset!=origin:continue
        if not all(a['t']<b['t'] and (b['t']-a['t'])%sec==0 for a,b in zip(bars,bars[1:])):continue
        # No synthetic interpolation; no unverified close at or after decision.
        if any(b['t']+sec-offset>origin for b in bars):continue
        out[f]={**r,'offset_seconds':offset}
    return out

def incumbent(rows,family,side):
    r=rows.get(family,{}).get(side)
    if not isinstance(r,dict):return 'missing','strict_evidence_missing'
    if r.get('kill_board',{}).get('paused') or r.get('reason') in {'Market not open','Fresh mark quote unavailable','Fresh closed-bar history unavailable','Paper contract validation failed','Book loss limit','Spread limit','Combined risk exceeds limit','Research Kill Board: new virtual entry paused','Shadow evaluation error'}:
        return 'blocked','incumbent_hard_gate'
    if r.get('eligible') is True or r.get('reason')=='Signal already simulated':return 'enter','incumbent_eligible'
    return 'abstain','incumbent_veto'

def evaluate(old, e, now, rule_map=None, *, _checked=None):
    """e は保存済み同時点の観測。旧IDの式がない場合も missing/pending を記録する。
    e の由来を検証するのは入力アダプターの責務。任意JSONは実績として認定しない。
    """
    rule_map=rule_map or {}
    p=placement(old,rule_map); f,b=p['family'],p['book']; x=b.split('/')
    def ret(status,reason,side=None,hours=None,score=None):
        if side in (1,-1):side={1:'BUY',-1:'SELL'}[side]
        if side not in ('BUY','SELL'):side=None
        if status=='enter' and (side is None or not pb.num(hours) or hours<=0):status,reason='missing','invalid_signal'
        return Decision(old,status,reason,side,int(hours*3600) if pb.num(hours) and hours>0 else None,
                        float(score) if pb.num(score) else None,p['counterfactual'])
    if p['state'] not in ('formula','formula_needs_incumbent'):
        return ret('pending','separate_existing_engine' if p['state'].startswith('existing_') else 'unported_protocol')
    try:
        require(isinstance(e,dict) and pair(e.get('symbol')) and isinstance(e.get('observation_id'),str) and e['observation_id'],'invalid_observation')
        require(pb.num(now) and valid_origin(e.get('observed_at'),now,180),'observation_stale_or_future')
        if _checked is None:
            canonical(e)  # NaN/Inf are not valid evidence.
        q=e['quote'];require(valid_origin(q.get('at'),now,120) and q['at']<=e['observed_at'],'invalid_quote_time')
        bid,ask=q['bid'],q['ask'];require(pb.num(bid) and pb.num(ask) and 0<bid<=ask,'invalid_quote')
        require(e.get('market')=='open','market_not_open')
        cap=e.get('spread_cap_pips')
        require(pb.num(cap) and cap>0,'spread_cap_unknown')
        spread=20000*(ask-bid)/(ask+bid)
        if (ask-bid)/(.01 if e['symbol'].endswith('JPY') else .0001)>cap or e.get('spread_ok') is not True:
            return ret('blocked','spread_gate')
        ctx=e.get('context',{})
        require(isinstance(ctx,dict),'context_invalid')
        for item in ctx.values():
            require(isinstance(item,dict) and (not item or valid_origin(item.get('at'),now,7200) and item['at']<=e['observed_at']),'context_stale_or_future')
        frames=frames_checked(e.get('frames',{}),e['observed_at']) if _checked is None else _checked
        if f!='risk':
            gate=anchor.blocked(ctx,True)
            if gate:return ret('blocked',gate)
        if f in ('pullback','risk'):
            pattern,mix,level,mode,vol=x[:5]
            feat,why=pb.features(frames,pattern,level,mode)
            hours=pb.PATTERNS[pattern][3]
            if f=='risk':
                trigger=frames.get(pb.PATTERNS[pattern][2],{}).get('bars',[])[-20:]
                rng=statistics.median(10000*math.log(z['h']/z['l']) for z in trigger) if trigger else None
                choices={arm:(res,h) for arm,res,h in risk_arms.decisions(feat,why,ctx,pattern,mix,level,vol,now,True,spread,rng)}
                if x[-1] not in choices:return ret('not_applicable','risk_group_absent')
                (status,reason,score,side),hours=choices[x[-1]]
            else:status,reason,score,side=pb.decide(feat,why,ctx,pattern,mix,level,vol,now,True)
            return ret(status,reason,side,hours,score)
        if f in ('ai_anchor','ai_role','market_mood'):
            fn={'ai_anchor':anchor.decisions,'ai_role':role.decisions,'market_mood':mood.pb_decisions}[f]
            rows,_=fn({**frames,'spread_ok':True},ctx,x[0],now)
            _,status,reason,score,side=next(r for r in rows if r[0]==b)
            return ret(status,reason,side,pb.PATTERNS[x[0]][3],score)
        if f in ('frequency','volume'):
            family,tf,tier=x;tf=int(tf)
            outer=e.get(f+'_features',{}); feat=outer.get('frames',{}).get(str(tf),{})
            require(valid_origin(feat.get('origin'),now,min(tf*60,3600)) and feat['origin']<=e['observed_at'],'feature_origin_missing')
            require(outer.get('spread_ok') is True and pb.num(outer.get('volatility')) and outer['volatility']<=1.5,'feature_risk_gate')
            rs=[]
            for side in ('BUY','SELL'):
                strict,reason=incumbent(e.get('incumbent',{}),family,side)
                d=1 if side=='BUY' else -1
                if f=='frequency':
                    if strict in ('missing','blocked') or tier in ('strict','strict_focus'):r=(strict,reason)
                    elif tier.startswith('divergence_'):
                        fr=frames.get('M'+str(tf),{}); bars=fr.get('bars',[]) if fr.get('origin')==feat['origin'] else []
                        r=frequency_focus.divergence(side,tier,outer,feat,ctx,now,e.get('focus',{}),bars)
                    elif tier.endswith('_focus'):
                        r=frequency_focus.hypothesis(family,side,tier,outer,feat,ctx,e.get('model',{}),e.get('prior',{}),now,e.get('focus',{}))
                    else:r=frequency.hypothesis(family,side,tier,outer,feat,ctx,e.get('model',{}),e.get('prior',{}),now)
                elif tier in ('control','confirmed'):
                    r=(strict,reason) if strict!='enter' or tier=='control' else ('enter','volume_confirmed') if volume.confirmation(family,feat,side) else ('abstain','volume_not_confirmed')
                else:
                    v=volume.signal(family,feat,e.get('participation',{})) if tier=='independent' else feat['direction']
                    r=('missing','feature_missing') if v is None else ('enter','volume_signal') if v==d else ('abstain','setup_not_met')
                rs.append((side,*r))
            accepted=[r for r in rs if r[1]=='enter']
            hours=1 if f=='frequency' else volume.horizon(tf)
            if len(accepted)==1:return ret('enter',accepted[0][2],accepted[0][0],hours)
            if len(accepted)>1:return ret('abstain','direction_conflict',hours=hours)
            for status in ('blocked','missing'):
                if any(r[1]==status for r in rs):return ret(status,next(r[2] for r in rs if r[1]==status),hours=hours)
            return ret('abstain','setup_not_met',hours=hours)
        if f=='relative_volume':
            fam,tf,basis=x; data=e['relative_features'][tf]
            require(valid_origin(data.get('origin_utc'),now,relative.FRAMES[tf]+180),'relative_origin_missing')
            v,ca=data.get('activity'),data.get('currency_activity')
            actual='price' if fam in relative.FAMILIES[-4:] else 'seasonal' if v and v['seasonal'] and (fam!='CASCADE' or ca and ca['seasonal']) else 'raw' if v and (fam!='CASCADE' or ca and not ca['seasonal'] and not v['seasonal']) else 'missing'
            if actual!=basis:return ret('not_applicable','different_activity_basis')
            if basis=='missing':return ret('missing','activity_missing')
            choices=[(s,ok) for ff,s,ok in relative.choices(data,v,ca,spread) if ff==fam]
            if not choices:return ret('abstain','setup_not_met')
            s,ok=choices[0]
            return ret('enter' if ok else 'missing' if ok is None else 'abstain','volume_filter_pass' if ok else 'volume_filter_not_met',s,min(24,max(1,4*relative.FRAMES[tf]/3600)))
        if f=='independent':
            panel={s:frames_checked(v,e['observed_at']) for s,v in e.get('peer_frames',{}).items() if pair(s)}
            panel[e['symbol']]=frames
            macro=e.get('macro')
            if macro:
                require(all(pb.num(macro.get(k)) for k in ('consensus_observed','released','observed')) and macro['consensus_observed']<macro['released']<=macro['observed']<=e['observed_at'] and macro.get('side') in (-1,1),'macro_time_order')
            side,reason,detail=independent.evaluate(b,e['symbol'],panel,now,macro)
            return ret('missing' if side is None else 'enter' if side else 'abstain',reason,side,(detail.get('deadline',now+independent.BOOKS[b][1]*60)-now)/3600)
        if f=='unified':
            r=rule_map[b];s,field,op,t,side,h=rulespec(r)
            require(r.get('id')==b and r.get('created',now)<=now,'rule_registration_time')
            for prerequisite in ('h1_bp','adx'):
                z=e.get('rule_features',{}).get(prerequisite,{})
                require(valid_origin(z.get('at'),now,3600) and z['at']<=e['observed_at'] and rules.finite(z.get('value')) is not None,'rule_prerequisite_missing')
            if s!='DISCOVERY':
                strict,reason=incumbent(e.get('incumbent',{}),s,side)
                if strict!='enter' or e.get('incumbent',{}).get(s,{}).get(side,{}).get('eligible') is not True:return ret(strict if strict!='enter' else 'abstain',reason,hours=h)
            if field=='baseline':return ret('enter','reference_baseline',side,h)
            raw=e.get('rule_features',{}).get(field)
            require(isinstance(raw,dict) and valid_origin(raw.get('at'),now,3600) and raw['at']<=e['observed_at'],'rule_feature_origin_missing')
            val=rules.finite(raw.get('value'))
            require(val is not None and rules.FEATURES[field][0]<=val<=rules.FEATURES[field][1],'rule_feature_missing_or_out_of_range')
            ok=val>=t if op=='ge' else val<=t
            return ret('enter' if ok else 'abstain','bounded_rule_match' if ok else 'bounded_rule_no_match',side,h,val)
        if f=='edge':
            if x[0]=='ROUND':
                qbars=anchor.frame_bars(frames,'M15',16,now)
                bars=anchor.frame_bars(frames,x[1],5,now)
                require(qbars and bars,'closed_history_missing')
                atr=statistics.mean(max(z['h'],a['c'])-min(z['l'],a['c']) for a,z in zip(qbars[-15:],qbars[-14:]))
                require(atr>0,'range_missing')
                step=.05 if e['symbol']=='MXNJPY' else .5 if e['symbol'].endswith('JPY') else .005
                hit=edge.rounded(bars,step)
                if hit and hit[0]==x[2] and hit[1]*(hit[2]+hit[1]*step-qbars[-1]['c'])>0:return ret('enter','round_level',hit[1],min(8,4*pb.FRAMES[x[1]]/3600))
                return ret('abstain','setup_not_met')
            health={}; quotes=e.get('quote_history',[])
            require(all(len(q)==3 and all(pb.num(v) for v in q) and 0<q[1]<q[2] and q[0]<=e['observed_at'] for q in quotes) and all(a[0]<b[0] for a,b in zip(quotes,quotes[1:])),'invalid_quote_history')
            if b in edge.FLOW_BOOKS:
                side,reason,hours=edge.flow(b,frames,quotes,now)
                return ret('missing' if side is None else 'enter' if side else 'abstain',reason,side,hours)
            for book,side,origin,hold,detail in mechanisms.signals(quotes,e['symbol'],now,frames,health):
                if book==b:return ret('enter','mechanism_signal',side,hold/3600)
            return ret('abstain' if health.get('MECHANISM')=='ready' and (b!='LIQUIDITY/reopen' or len(quotes)>=20 and now-quotes[-1][0]<=120 and all(b[0]-a[0]<=120 for a,b in zip(quotes,quotes[1:]))) else 'missing','mechanism_no_signal_or_missing')
        if f=='universe':
            return universe_signal(e,x,frames,now,spread,ret)
        return ret('pending','unknown_protocol')
    except (KeyError,TypeError,ValueError,IndexError,ZeroDivisionError,OverflowError,AttributeError,StopIteration,ZoneInfoNotFoundError) as exc:
        return ret('missing',str(exc) if isinstance(exc,ValueError) else type(exc).__name__)

def rulespec(r):
    from .registry import ident_rule
    ident,spec=ident_rule(r)
    require(ident==r.get('id'),'rule_hash_mismatch')
    return spec

def universe_signal(e,x,frames,now,spread,ret):
    # Rebuild price panel from closed bars; do not trust a future-computed target.
    panel={}
    for symbol,raw in {**e.get('peer_frames',{}),e['symbol']:frames}.items():
        if not pair(symbol):continue
        fs=frames_checked(raw,e['observed_at'])
        offsets={r['offset_seconds'] for r in fs.values()}
        if len(offsets)!=1:continue
        panel[symbol]={'clock_offset':next(iter(offsets)),'frames':{f:[(b['t'],b['c']) for b in r['bars']] for f,r in fs.items()}}
    symbol=e['symbol']; family,tf=x[:2]; horizon={'M15':2,'H1':6,'H4':12,'D1':24}.get(tf,2)
    if symbol not in panel:return ret('missing','panel_missing')
    if tf=="H1" and "currency_h1" in e:
        off=panel[symbol]["clock_offset"]
        for peer,bars in e["currency_h1"].items():
            if peer==symbol or not pair(peer) or len(bars)!=13:
                continue
            if (all(type(t) is int and t%3600==0 and pb.num(c) and c>0 for t,c in bars)
                    and 0<=e["observed_at"]-(bars[-1][0]+3600-off)<3600
                    and universe.contiguous(bars,"H1",off)):
                panel[peer]={"clock_offset":off,"frames":{"H1":bars}}
    if family=='SESSION':
        q={**panel[symbol],'at':e['quote']['at'],'broker':e['quote']['at']+panel[symbol]['clock_offset']}
        for book,_,action,trend in universe.session_signals(q,now):
            if book=='/'.join(x):return ret('enter' if abs(action)>=max(3,2*(spread+1)) and abs(trend)>=5 else 'abstain','session_threshold',pb.sign(action),2)
        return ret('missing','session_window_or_panel_missing')
    if family.startswith('PROPAGATION'):
        h=universe.relative(panel,'H1',symbol);m=universe.relative(panel,'M15',symbol,n=4)
        if not h or not m or not 0<=m[1]+900-(h[1]+3600)<=3600:return ret('missing','cross_frame_alignment')
        v=h[0]-m[2]; threshold=abs(h[0])>=max(5,2*(spread+1))
        if family.endswith('PERSIST'):
            hp=universe.persistent_relative(panel,'H1',symbol)
            if not hp:return ret('missing','persistence_missing')
            threshold=min(abs(z[0]) for z in hp)>=max(5,3*(spread+1))
        ok=threshold and v*h[0]>0 and h[0]*m[2]<=0
    else:
        sig=universe.relative(panel,tf,symbol)
        if not sig:return ret('missing','target_excluded_panel_missing')
        v,_,actual=sig
        if family=='RESIDUAL':
            v-=actual;ok=abs(v)>=max(8,float(x[2][1:])*(spread+1))
        else:
            threshold=abs(v)>=max(5,2*(spread+1))
            if family.endswith('PERSIST'):
                p=universe.persistent_relative(panel,tf,symbol)
                if not p:return ret('missing','persistence_missing')
                threshold=min(abs(z[0]) for z in p)>=max(5,3*(spread+1))
            ok=threshold and (v*actual<=0 if 'LAG' in family else v*actual>0)
    return ret('enter' if ok else 'abstain','relative_threshold',pb.sign(v),horizon,v)
