# Fx_II e1fd145, fxii/mesh_research.py — research math only; no I/O.
from collections import Counter, defaultdict
import math, statistics
from . import economics as opp, entry as timing, trailing as native_exit

DAY = 86400

GRACE = timing.GRACE

CORE = ('USDJPY','MXNJPY','AUDJPY','AUDUSD')

HOLDS = ('KEEP','TREND_OPPOSED','RELATIVE_OPPOSED','AI_REVERSE','ACTIVITY_WEAK','THESIS_LOST','FUND_REVERSE','TECH_REVERSE','FUND_NEUTRAL','FUND_CONF_WEAK','MOOD_REVERSE')

NATIVE_FIXED=tuple('NATIVE/'+v for v in native_exit.VARIANTS)

NATIVE_LONG=tuple('NATIVE/'+v for v in ('TR-10','TR-20','TR-30','TR-40','TR-ATR'))

LONG_EXITS=('TRAIL20_NO_TIME',*(v+'_NO_TIME' for v in NATIVE_LONG))

EXITS = ('TIME','STOP_ATR','TARGET_ATR','BRACKET','TRAIL20','TRAIL30','BREAKEVEN','STAGNATION',*NATIVE_FIXED,*LONG_EXITS)

FORECAST_SOURCES=tuple('source/forecast/'+v for v in ('momentum','reversal','cross_currency','ridge','cross_ridge','regime_ridge','ensemble'))

RRL_SOURCES=tuple('source/rrl/'+v for v in ('RRL_PROFIT','RRL_SHARPE','RRL_DOWNSIDE','RRL_REGIME','RRL_EXIT','RRL_MESH','RRL_MULTIPAIR'))

NATIVE_BOOKS=('A_TREND','B_LEAD','C_REVERSAL','D_CARRY','E_ROLLOVER','F_PULLBACK','G_FUND','H_TECH','I_HORIZON','J_DIVERGENCE','K_PROPAGATION','L_ADAPTIVE')

NATIVE_SOURCES=tuple('source/native/'+v for v in NATIVE_BOOKS)

LAYERS = {
    'direction': ('L1 方向・売買原理', ('ANY','TREND','RELATIVE','AI_TECH','AI_FUND','CURRENCY_FUND','REBOUND','RELATIVE_ACTIVITY',*('recorded/'+v for v in NATIVE_BOOKS),*FORECAST_SOURCES,*RRL_SOURCES)),
    'symbol': ('L2 通貨選択', ('ALL','CORE','EXPANDED','RELATIVE_TOP3','LOW_SPREAD_TOP3','BROKER_READY','DYNAMIC_TOP3')),
    'regime': ('L3 相場環境', ('ALL','TREND','RANGE','HIGH_VOL','NORMAL_VOL','RISING_VOL')),
    'veto': ('L4 見送り判断', ('ALLOW','RECORDED_ACCEPT','RELATIVE_ALIGNED','AI_ALIGNED','ACTIVITY_ALIGNED','LOW_COST','NORMAL_SPREAD','SKIP')),
    'entry': ('L5 エントリータイミング', timing.policies(86400)),
    'hold': ('L6 保有継続', HOLDS),
    'exit': ('L7 決済タイミング', EXITS),
    'risk': ('L8 仮想リスク配分', ('FIXED','ATR_NORMALIZED','HALF_RISK')),
    'portfolio': ('L9 仮想ポートフォリオ', ('ALL','PAIR_EXCLUSIVE','CURRENCY_EXCLUSIVE')),
    'lifecycle': ('L10 戦略ライフサイクル', ('FIXED','EVIDENCE_GATE','REGIME_GATE','RETEST')),
}

DEFAULT = {k:opts[0] for k,(_,opts) in LAYERS.items()}

REFERENCES = {'reference': DEFAULT,
              **{k:dict(DEFAULT,entry=k) for k in timing.policies(86400) if k!='IMMEDIATE'},
              **{'exit/'+k:dict(DEFAULT,exit=k) for k in EXITS if k!='TIME'},
              **{'hold/'+k:dict(DEFAULT,hold=k) for k in HOLDS if k!='KEEP'}}

def known(v):
    return opp.finite(v)

def direction_modules(f,side,at):
    s=opp.sign(side);out=[]
    if f.get('trend')==s:out.append('TREND')
    rel=f.get('relative')
    if known(rel) and rel*s>0:out.append('RELATIVE')
    for kind,tag in (('technical','AI_TECH'),('fundamental','AI_FUND')):
        a=f.get('ai',{}).get(kind,{})
        if a.get('direction')==side and known(a.get('origin')) and 0<=at-a['origin']<min(7200,a.get('horizon',60)*60):out.append(tag)
    proj=f.get('currency_fundamental',{})
    if isinstance(proj,dict) and known(proj.get('score')) and proj['score']*s>=.15 and proj.get('ids'):
        out.append('CURRENCY_FUND')
    n=f.get('normalized_rebound');p=f.get('prior_direction')
    if known(n) and n*s>=.15 and p==-s:out.append('REBOUND')
    if timing.confirm_context([dict(at=at,features=f)],at,side) is True:out.append('RELATIVE_ACTIVITY')
    return out

def initial_context(f,side):
    ai=f.get('ai',{})
    values=[a.get('direction') for a in ai.values() if a.get('direction') in ('BUY','SELL','NEUTRAL')]
    return {'trend':f.get('trend'),'relative':f.get('relative'),
            'ai':values,'activity':f.get('activity_ratio'),'slope':f.get('activity_slope')}

def trigger(status,at,reason,**extra):
    return dict(status=status,at=at,reason=reason,**extra)

def factors(quotes,contexts,at,horizon,side,atr,seed,*,long=False,frozen_entries=None):
    """One shared entry computation; each unique entry fill evaluated once.
    Stop/target/trail thresholds use the sampled executable-price economics.
    No-time trailing has a 24h right-censor boundary, never a time exit."""
    qlist=sorted((dict(q) for q in quotes if opp.valid(q)),key=lambda q:q['at'])
    entries=timing.evaluate(qlist,contexts,at,horizon,side,atr,seed) if frozen_entries is None else frozen_entries['entries']
    paths={};by_at={q['at']:q for q in qlist}
    for e in entries.values():
        if e['status']!='filled' or e['at'] in paths:continue
        if e['at'] not in by_at:continue
        a=by_at[e['at']];end=at+(max(horizon,DAY) if long else horizon)
        seq=[q for q in qlist if a['at']<q['at']<=end+GRACE]
        paths[e['at']]=exit_factors(a,seq,contexts,end,side,atr,long)
    return dict(entries={k:{'status':e['status'],'at':e.get('at'),'reason':e['reason']} for k,e in entries.items()},paths={str(k):v for k,v in paths.items()},
                immediate=entries.get('IMMEDIATE') if frozen_entries is None else frozen_entries['immediate'])

def exit_factors(a,quotes,contexts,end,side,atr,long=False):
    x={};h={};last=a['at'];peak=0.;s=opp.sign(side)
    variants={v:[False,0.] for v in (NATIVE_LONG if long else NATIVE_FIXED)}
    entry=a['ask'] if side=='BUY' else a['bid'];sl=entry-s*2*atr;target=entry+s*1.5*atr
    base=opp.middle(a);risk=atr/base*10000
    ctx=sorted(contexts,key=lambda r:r['at']);i=0;current=None
    initial=None
    while i<len(ctx) and ctx[i]['at']<=a['at']:
        current=ctx[i];i+=1
    if current and a['at']-current['at']<=180:initial=initial_context(current['features'],side)
    def event(q,reason):
        p,c=opp.economics(a,q,side)
        return dict(timing.pay(a,q,side,reason),status='filled',at=q['at'],mid_bp=p,spread_bp=c,friction_bp=1.)
    def unknown(name,t,reason='context_missing'):h.setdefault(name,trigger('missing',t,reason))
    for q in quotes:
        t=q['at']
        if t-last>GRACE:
            for name in HOLDS[1:]:unknown(name,last+GRACE,'quote_gap')
            for name in EXITS[1:]:x.setdefault(name,trigger('missing',last+GRACE,'quote_gap'))
        last=t
        while i<len(ctx) and ctx[i]['at']<=t:
            current=ctx[i];i+=1
        f=current['features'] if current and t-current['at']<=180 else {}
        c=initial_context(f,side)
        conditions={
            'TREND_OPPOSED': c['trend']==-s if initial and initial['trend']==s and c['trend'] in (-1,0,1) else None,
            'RELATIVE_OPPOSED': c['relative']*s<0 if initial and known(initial['relative']) and initial['relative']*s>0 and known(c['relative']) else None,
            'AI_REVERSE': ('SELL' if side=='BUY' else 'BUY') in c['ai'] if initial and side in initial['ai'] and c['ai'] else None,
            'ACTIVITY_WEAK': c['activity']<.8 and c['slope']<0 if initial and known(initial['activity']) and known(c['activity']) and known(c['slope']) else None,
        }
        for kind,name in (('fundamental','FUND_REVERSE'),('technical','TECH_REVERSE')):
            j=f.get('ai',{}).get(kind,{})
            fresh=known(j.get('origin')) and a['at']<j['origin']<=t and t-j['origin']<7200 and known(j.get('confidence'))
            # A fresh unchanged prior thesis is a known non-reversal, not a
            # missing prediction; origin newer than entry required to trigger.
            present=known(j.get('origin')) and 0<=t-j['origin']<7200 and known(j.get('confidence'))
            conditions[name]=(fresh and j.get('direction')==('SELL' if s==1 else 'BUY') and j['confidence']>=.65) if present else None
            if kind=='fundamental':
                conditions['FUND_NEUTRAL']=(fresh and j.get('direction')=='NEUTRAL' and j['confidence']>=.65) if present else None
                conditions['FUND_CONF_WEAK']=(fresh and j['confidence']<.6) if present else None
        mood=f.get('mood')
        conditions['MOOD_REVERSE']=mood==('down' if s==1 else 'up') if mood in ('up','down','flat') else None
        possible=[conditions[k] for k in ('TREND_OPPOSED','RELATIVE_OPPOSED','AI_REVERSE')]
        conditions['THESIS_LOST']=True if any(v is True for v in possible) else False if any(v is False for v in possible) else None
        for name,condition in conditions.items():
            if name in h:continue
            if condition is None:unknown(name,t)
            elif condition:h[name]=event(q,name)
        net=timing.pay(a,q,side,'mark')['ev'];peak=max(peak,net)
        tests={'STOP_ATR':net<=-2*risk,'TARGET_ATR':net>=1.5*risk,
               'BRACKET':net<=-2*risk or net>=1.5*risk,
               'TRAIL20':net<=-2*risk or peak>=max(5,.5*risk) and net<=.8*peak,
               'TRAIL30':net<=-2*risk or peak>=max(5,.5*risk) and net<=.7*peak,
               'BREAKEVEN':net<=-2*risk or peak>=risk and net<=0,
               'STAGNATION':net<=-2*risk or t-a['at']>=1800 and peak<.2*risk,
               'TRAIL20_NO_TIME':net<=-2*risk or peak>=max(5,.5*risk) and net<=.8*peak}
        if not long:tests.pop('TRAIL20_NO_TIME')
        for name,yes in tests.items():
            if yes and name not in x:x[name]=event(q,name)
        # Reuse legacy trailing math, but frozen standardized ATR stop/target
        # and observed executable prices, not historical book lot/target fits.
        for v,st in variants.items():
            name=v+'_NO_TIME' if long else v
            if name in x:continue
            if min(entry,sl,target)<=0:x[name]=trigger('missing',t,'invalid_standardized_levels');continue
            armed,pk,_,why=native_exit.advance(side,entry,sl,target,q['bid'] if s==1 else q['ask'],v.split('/')[1],atr,*st)
            st[:]=[armed,pk]
            if why:x[name]=event(q,name+'/'+why)
        if t>=end:
            x['TIME']=event(q,'time')
            break
    deadline=x.get('TIME',trigger('missing',end,'deadline_quote_missing'))
    for name in HOLDS:h.setdefault(name,trigger('no_trigger',end,'continue'))
    for name in EXITS:
        if name in LONG_EXITS:
            x.setdefault(name,trigger('censored' if long and deadline['status']=='filled' else 'missing' if long else 'pending',end,'right_censored' if long else 'long_observation_pending'))
        else:x.setdefault(name,deadline)
    return dict(hold=h,exit=x,risk_bp=risk)

def gate(row,config):
    f=row['features'];selectors=row['selectors'];sources=row['sources'];side=row['side'];s=opp.sign(side)
    sym=row['symbol'];choices=[]
    d=config['direction']
    # Direction is a source selection, not a failed trade.
    if d!='ANY' and d not in sources:return 'not_applicable','direction_not_registered'
    v=config['symbol']
    choices.append({'ALL':True,'CORE':sym in CORE,'EXPANDED':sym not in CORE,'RELATIVE_TOP3':selectors.get('relative_top3'),'LOW_SPREAD_TOP3':selectors.get('low_spread_top3'),'BROKER_READY':selectors.get('broker_ready'),'DYNAMIC_TOP3':selectors.get('dynamic_top3')}[v])
    rg=config['regime'];condition=f.get('condition');vol=f.get('volatility');ratio=f.get('atr_ratio')
    choices.append({'ALL':True,'TREND':condition in ('trend','relative_trend') if condition not in (None,'unknown') else None,
                    'RANGE':condition in ('range','relative_range') if condition not in (None,'unknown') else None,
                    'HIGH_VOL':vol=='high' if vol not in (None,'unknown') else None,
                    'NORMAL_VOL':vol=='normal' if vol not in (None,'unknown') else None,
                    'RISING_VOL':ratio>1 if known(ratio) else None}[rg])
    ai=f.get('ai',{});ai_dirs=[a['direction'] for a in ai.values() if a.get('direction') in ('BUY','SELL','NEUTRAL')]
    accepted=[v['decision'] for n,v in sources.items() if n==d or d=='ANY' and n.startswith(('source/','recorded/'))]
    recorded=True if 'accepted' in accepted else False if 'rejected' in accepted else None
    atr=f.get('atr_bp');spread=selectors.get('spread_bp');rel=f.get('relative')
    choices.append({'ALLOW':True,'RECORDED_ACCEPT':recorded,
                    'RELATIVE_ALIGNED':s*rel>0 if known(rel) else None,
                    'AI_ALIGNED':all(x==side for x in ai_dirs) if ai_dirs else None,
                    'ACTIVITY_ALIGNED':timing.confirm_context([dict(at=row['at'],features=f)],row['at'],side),
                    'LOW_COST':(spread+1)<=.15*atr if known(spread) and known(atr) and atr>0 else None,
                    'NORMAL_SPREAD':selectors['spread_ratio']<=2 if known(selectors.get('spread_ratio')) else None,
                    'SKIP':False}[config['veto']])
    p=row['policy_evidence'];lc=config['lifecycle']
    prior=p if d=='ANY' else p.get('modules',{}).get(d,{})
    ev=prior.get('regime' if lc=='REGIME_GATE' else 'overall',{'state':'insufficient'})
    lifecycle=True if lc=='FIXED' else None if ev['state']=='insufficient' else ev['state']=='observing' or lc=='RETEST' and int(row['at']//DAY)%7==0
    choices.append(lifecycle)
    if any(v is False for v in choices):return 'skipped','gate_rejected'
    if any(v is None for v in choices):return 'missing','gate_evidence_missing'
    return 'eligible',''

def compose(row,config):
    status,reason=gate(row,config)
    if status=='skipped':return dict(status=status,ev=0.,stress2=0.,stress3=0.,reason=reason)
    if status!='eligible':return dict(status=status,reason=reason)
    data=row['long_outcome'] if config['exit'] in LONG_EXITS else row['outcome']
    if data is None:return dict(status='pending')
    e=data['entries'].get(config['entry'])
    if not e:
        if config['entry'] not in timing.policies(row['horizon']):return dict(status='not_applicable',reason='entry_horizon_incompatible')
        return dict(status='missing',reason='entry_missing')
    if e['status']=='cancelled':return dict(status='cancelled',ev=0.,stress2=0.,stress3=0.,reason=e['reason'])
    if e['status']!='filled':return dict(status='missing',reason=e['reason'])
    path=data['paths'].get(str(e['at']))
    if path is None:return dict(status='missing',reason='factor_missing')
    x=path['exit'][config['exit']];h=path['hold'][config['hold']]
    if h['status'] in ('filled','missing') and h['at']<=x['at']:x=h
    if x['status']!='filled':return dict(status=x['status'],reason=x['reason'])
    risk=path['risk_bp'];scale=1. if config['risk']=='FIXED' else .5 if config['risk']=='HALF_RISK' else min(2.,10/max(risk,1e-9))
    carry=x.get('nominal_carry_bp')
    return dict(status='filled',reason=x['reason'],entry_at=e['at'],exit_at=x['at'],ev=x['ev']*scale,stress2=x['stress2']*scale,stress3=x['stress3']*scale,scale=scale,
                nominal_carry_bp=carry*scale if known(carry) else None)

def portfolio(rows,config):
    # Conservative reservations use predeclared maximum observation window,
    # never realized profit or a future early exit. Order deterministic.
    reservations={};seen=set()
    for row in rows:
        status,_=gate(row,config)
        if status=='not_applicable':continue
        ident=(row['symbol'],row['side'],int(row['at']//3600),row['horizon'])
        if ident in seen:continue
        if config['entry'] not in timing.policies(row['horizon']):continue
        seen.add(ident)
        keys=[] if config['portfolio']=='ALL' else [row['symbol']] if config['portfolio']=='PAIR_EXCLUSIVE' else [row['symbol'][:3],row['symbol'][3:]]
        if status=='eligible' and any(reservations.get(k,0)>row['at'] for k in keys):
            result=dict(status='skipped',reason='portfolio_overlap',ev=0.,stress2=0.,stress3=0.)
        else:
            if status=='eligible':
                for k in keys:reservations[k]=row['at']+(max(row['horizon'],DAY) if config['exit'] in LONG_EXITS else row['horizon'])+GRACE
            result=compose(row,config)
        yield row,result

def summarize(rows,config,after,symbol='ALL',horizon=0):
    counts=Counter();vs=[];ds=defaultdict(list);matched=[];reasons=Counter();missed=avoided=0.;n_missed=n_avoided=skip_matched=0
    # Unique per symbol/hour/side/horizon (do not count near-identical source paths).
    seen=set()
    for row,x in portfolio(rows,config):
        if row['at']<after or x['status']=='not_applicable' or symbol!='ALL' and row['symbol']!=symbol or horizon and row['horizon']!=horizon:continue
        key=(row['symbol'],row['side'],int(row['at']//3600),row['horizon'])
        if key in seen:continue
        seen.add(key);counts[x['status']]+=1;reasons[x.get('reason',x['status'])]+=1
        if x['status'] not in ('filled','cancelled','skipped'):continue
        vs.append(x);ds[int(row['at']//DAY)].append(x['stress2'])
        base=(row['outcome'] or {}).get('immediate',{})
        if base.get('status')=='filled':
            matched.append(x['stress2']-base['stress2'])
            if x['status'] in ('skipped','cancelled'):
                skip_matched+=1
                if base['ev']>0:missed+=base['ev'];n_missed+=1
                elif base['ev']<0:avoided-=base['ev'];n_avoided+=1
    def avg(xs):return statistics.mean(xs) if xs else None
    daily=[statistics.mean(v) for v in ds.values()]
    trades=[x for x in vs if x['status']=='filled']
    # Cumulative settled normalized research P&L, not account drawdown.
    equity=peak=dd=0.
    for v in sorted(trades,key=lambda v:v['exit_at']):
        equity+=v['ev'];peak=max(peak,equity);dd=max(dd,peak-equity)
    pnl=[v['ev'] for v in trades];g=sum(v for v in pnl if v>0);l=-sum(v for v in pnl if v<0)
    carry=[v for v in trades if known(v.get('nominal_carry_bp'))]
    return dict(counts=dict(counts),n=len(vs),closed=len(trades),days=len(daily),
                ev=avg([v['ev'] for v in vs]),stress2=avg([v['stress2'] for v in vs]),stress3=avg([v['stress3'] for v in vs]),
                win_rate=100*sum(v>0 for v in pnl)/len(pnl) if pnl else None,pf=g/l if l else None,
                lcb=avg(daily)-1.96*statistics.stdev(daily)/math.sqrt(len(daily)) if len(daily)>=5 else None,
                matched=len(matched),delta=avg(matched),missed_gain=missed if matched else None,avoided_loss=avoided if matched else None,
                max_drawdown=dd if trades else None,carry_known=len(carry),nominal_carry=avg([v['nominal_carry_bp'] for v in carry]),net_with_nominal_carry=avg([v['ev']+v['nominal_carry_bp'] for v in carry]),avg_win=avg([v for v in pnl if v>0]),avg_loss=avg([v for v in pnl if v<0]),
                payoff=g/len([v for v in pnl if v>0])/(l/len([v for v in pnl if v<0])) if g and l else None,
                missed_count=n_missed,avoided_count=n_avoided,skip_matched=skip_matched,reasons=dict(reasons),
                state='exploratory' if len(trades)>=30 and len(daily)>=5 else 'collecting')

# Canonical serialization is shared by the pure research engine and ledger.
import json
def encode(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))

def decode(v, default=None):
    return json.loads(v) if v is not None else default
