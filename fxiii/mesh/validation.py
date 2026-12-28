# Fx_II e1fd145, fxii/mesh_validation.py — research math only; no I/O.
import hashlib, math, statistics as st
from collections import Counter, defaultdict
from . import core as m

DAY=m.DAY

MAX_CANDIDATES=144

SCHEMA="""
CREATE TABLE IF NOT EXISTS mv_candidates(account INTEGER,server TEXT,id TEXT,config TEXT,registered REAL,cohort TEXT,stage INTEGER,parent TEXT,state TEXT,PRIMARY KEY(account,server,id));
CREATE TABLE IF NOT EXISTS mv_parked(account INTEGER,server TEXT,id TEXT,at REAL,reason TEXT,PRIMARY KEY(account,server,id));
CREATE TABLE IF NOT EXISTS mv_dirty(account INTEGER,server TEXT,day INTEGER,PRIMARY KEY(account,server,day));
CREATE TABLE IF NOT EXISTS mv_registry(account INTEGER,server TEXT,started REAL,last_cycle INTEGER,PRIMARY KEY(account,server));
CREATE TABLE IF NOT EXISTS mv_daily(account INTEGER,server TEXT,id TEXT,day INTEGER,symbol TEXT,horizon INTEGER,regime TEXT,data TEXT,PRIMARY KEY(account,server,id,day,symbol,horizon,regime));
CREATE INDEX IF NOT EXISTS mv_daily_scope ON mv_daily(account,server,day,symbol,horizon,regime,id);
CREATE TABLE IF NOT EXISTS mv_history(account INTEGER,server TEXT,day INTEGER,id TEXT,at REAL,data TEXT,PRIMARY KEY(account,server,day,id));
CREATE TABLE IF NOT EXISTS mv_transitions(account INTEGER,server TEXT,id TEXT,at REAL,state TEXT,reason TEXT,PRIMARY KEY(account,server,id,at));
CREATE TRIGGER IF NOT EXISTS mv_insert AFTER INSERT ON mesh_events BEGIN
 INSERT OR IGNORE INTO mv_dirty VALUES(new.account,new.server,CAST(new.at/86400 AS INTEGER));
END;
CREATE TRIGGER IF NOT EXISTS mv_mature AFTER UPDATE OF outcome,long_outcome ON mesh_events BEGIN
 INSERT OR IGNORE INTO mv_dirty VALUES(new.account,new.server,CAST(new.at/86400 AS INTEGER));
END;
"""

def register(db,key,c,at,cohort,stage,parent=None):
    body=m.encode(c)
    ident=hashlib.sha256((cohort+body).encode()).hexdigest()[:16]
    db.execute('INSERT OR IGNORE INTO mv_candidates VALUES(?,?,?,?,?,?,?,?,?)',(*key,ident,body,at,cohort,stage,parent,'collecting'))
    return ident

def initialize(db,key,now):
    if db.execute('SELECT 1 FROM mv_registry WHERE account=? AND server=?',key).fetchone():return
    db.execute('INSERT INTO mv_registry VALUES(?,?,?,?)',(*key,now,-1))
    db.execute('INSERT OR IGNORE INTO mv_dirty SELECT account,server,CAST(at/86400 AS INTEGER) FROM mesh_events WHERE account=? AND server=? GROUP BY 1,2,3',key)
    # Retrospective descriptive controls, not independent prospective proof.
    for c in m.REFERENCES.values():register(db,key,c,0,'archive',0)
    # Same preregistered components evaluated on a new prospective cohort.
    register(db,key,m.DEFAULT,now,'forward',0)
    options={'direction':('TREND','RELATIVE','AI_TECH','AI_FUND','CURRENCY_FUND','REBOUND','RELATIVE_ACTIVITY',*('recorded/'+v for v in m.NATIVE_BOOKS),*m.FORECAST_SOURCES),
             'entry':('RANDOM_DELAY','WAIT_5M','WAIT_15M','SPREAD','CONFIRM','PULLBACK','JOINT','ACTIVITY_RELATIVE'),
             'veto':('LOW_COST','RELATIVE_ALIGNED','AI_ALIGNED','RECORDED_ACCEPT','NORMAL_SPREAD','SKIP'),
             'exit':('BRACKET','TRAIL20','TRAIL20_NO_TIME','BREAKEVEN'),
             'hold':('TREND_OPPOSED','THESIS_LOST','FUND_REVERSE'),
             'symbol':('LOW_SPREAD_TOP3','DYNAMIC_TOP3'),
             'regime':('TREND','RANGE','NORMAL_VOL'),
             'risk':('HALF_RISK','ATR_NORMALIZED'),
             'portfolio':('PAIR_EXCLUSIVE','CURRENCY_EXCLUSIVE'),
             'lifecycle':('EVIDENCE_GATE','REGIME_GATE','RETEST')}
    for layer,vals in options.items():
        for v in vals:
            register(db,key,dict(m.DEFAULT,**{layer:v}),now,'forward',1)

def add(stats,row,x):
    status=x['status']
    # A digest of identical evaluated opportunity/outcome paths. Used only for
    # observed equivalence, not to imply the rules are universally identical.
    digest=stats.get('signature','')
    stats['signature']=hashlib.sha256((digest+m.encode([row['symbol'],row['side'],row['at'],row['horizon'],status,x.get('entry_at'),x.get('exit_at'),x.get('ev'),x.get('stress2'),x.get('stress3')])).encode()).hexdigest()
    stats['counts'][status]+=1
    b=(row['outcome'] or {}).get('immediate',{})
    if b.get('status')=='filled':
        stats['baseline']+=1
        if status in ('filled','skipped','cancelled'):
            stats['matched']+=1
            stats['baseline_ev']+=b['ev'];stats['delta2']+=x['stress2']-b['stress2']
            # Matched random-delay control from the very same recorded path.
            control=m.compose(row,dict(m.DEFAULT,entry='RANDOM_DELAY'))
            if control['status'] in ('filled','cancelled','skipped'):
                stats['random_n']+=1;stats['random_delta2']+=x['stress2']-control['stress2']
            for k in ('ev','stress2','stress3'):stats['policy_'+k]+=x[k]
            if status!='filled':
                stats['skip_matched']+=1
                stats['avoided']+=max(0.,-b['ev']);stats['missed']+=max(0.,b['ev'])
                stats['veto_delta2']-=b['stress2']
    if status=='filled':
        for k in ('ev','stress2','stress3'):stats['trade_'+k]+=x[k]
        stats['wins']+=int(x['ev']>0)
        stats['gains']+=max(0.,x['ev']);stats['losses']+=max(0.,-x['ev'])
        stats['mid']+=0. if not m.known(x.get('ev')) else 2*x['ev']-x['stress2']
        stats['cost']+=x['ev']-x['stress2']
        if m.known(x.get('nominal_carry_bp')):
            stats['carry_known']+=1;stats['carry']+=x['nominal_carry_bp']
    spread=row['selectors'].get('spread_bp')
    if m.known(spread):
        stats['spread_n']+=1;stats['spread_sum']+=spread
        ratio=row['selectors'].get('spread_ratio')
        band='unknown' if not m.known(ratio) else 'shock' if ratio>2 else 'normal'
        session=('UTC00-08','UTC08-16','UTC16-24')[int(row['at']//3600)%24//8]
        expected=row['selectors'].get('expected_session','unknown')
        watch='year_end' if row['selectors'].get('year_end_watch') else 'ordinary_or_unrecorded'
        bucket=band+'/'+session+'/'+expected+'/'+watch
        if status in ('filled','skipped','cancelled'):
            stats['band_'+bucket+'_n']+=1;stats['band_'+bucket+'_ev']+=x['stress2']

def blank():
    return defaultdict(float,counts=Counter())

def block(db,key,day):
    rows=[]
    for r in db.execute('SELECT * FROM mesh_events WHERE account=? AND server=? AND at>=? AND at<? ORDER BY at,symbol,side,horizon',(*key,day*DAY,(day+1)*DAY)):
        row=dict(r)
        for k in ('sources','features','selectors','policy_evidence','outcome','long_outcome'):row[k]=m.decode(row[k])
        rows.append(row)
    candidates=db.execute('SELECT c.*,p.at parked_at FROM mv_candidates c LEFT JOIN mv_parked p USING(account,server,id) WHERE c.account=? AND c.server=? AND c.registered<? AND (p.at IS NULL OR p.at>?)',(*key,(day+1)*DAY,day*DAY)).fetchall()
    db.execute('DELETE FROM mv_daily WHERE account=? AND server=? AND day=?',(*key,day))
    for c in candidates:
        config=m.decode(c['config']);groups=defaultdict(blank);intervals=[]
        # Explicit UTC daily independent portfolio reset; risks are hypothetical.
        # Restrict new trials to future registered decisions AND receipt times.
        eligible=(r for r in rows if r['at']>=c['registered'] and r['received_at']>=c['registered'] and (c['parked_at'] is None or r['at']<c['parked_at']))
        for row,x in m.portfolio(eligible,config):
            regime=str(row['features'].get('condition','unknown'))
            # one canonical leaf; exact filters do not multiply samples
            leaf=(row['symbol'],row['horizon'],regime)
            add(groups[leaf],row,x)
            if x['status']=='filled' and day*DAY<=x['entry_at']<=x['exit_at']<(day+1)*DAY:
                intervals.append((x['exit_at'],x['entry_at'],leaf))
        # Conservative globally non-overlapping time-interval proxy over
        # actual entries/exits wholly within each UTC day.
        end=day*DAY
        for exit_at,entry_at,leaf in sorted(intervals):
            if entry_at>=end:
                groups[leaf]['nonoverlap']+=1;end=exit_at
        for (symbol,horizon,regime),s in groups.items():
            db.execute('INSERT INTO mv_daily VALUES(?,?,?,?,?,?,?,?)',(*key,c['id'],day,symbol,horizon,regime,m.encode(s)))
    db.execute('DELETE FROM mv_dirty WHERE account=? AND server=? AND day=?',(*key,day))

def combine(dst,src):
    for k,v in src.items():
        if k=='counts':dst[k].update(v)
        elif k=='signature':dst[k]=hashlib.sha256((dst.get(k,'')+v).encode()).hexdigest()
        else:dst[k]+=v

def avg(s,k,n):
    return s[k]/n if n else None

def metrics(days,tests):
    all_=blank()
    for _,s in days:combine(all_,s)
    n=all_['counts']['filled'];match=all_['matched'];skip=all_['skip_matched']
    daily=[s['policy_stress2']/s['matched'] for _,s in days if s['matched']]
    # Conservative one-sided multiple-comparison bound on daily means.
    # Days need not be statistically independent; promotion remains research-only.
    z=st.NormalDist().inv_cdf(1-.05/max(1,tests))
    lcb=st.mean(daily)-z*st.stdev(daily)/math.sqrt(len(daily)) if len(daily)>=5 else None
    path=peak=dd=0.
    series=[]
    for day,s in days:
        path+=s['trade_ev'];peak=max(peak,path);dd=max(dd,peak-path)
        series.append(dict(day=day,ev=avg(s,'policy_ev',s['matched']),trade_ev=avg(s,'trade_ev',s['counts']['filled']),
                           stress2=avg(s,'policy_stress2',s['matched']),closed=s['counts']['filled'],pnl=path,drawdown=dd,
                           win_rate=avg(s,'wins',s['counts']['filled']),pf=s['gains']/s['losses'] if s['losses'] else None))
    return dict(closed=n,nonoverlap_proxy=all_['nonoverlap'],counts=dict(all_['counts']),matched=match,baseline=all_['baseline'],skip_matched=skip,days=len(daily),
        trade_ev=avg(all_,'trade_ev',n),trade_stress2=avg(all_,'trade_stress2',n),trade_stress3=avg(all_,'trade_stress3',n),
        policy_ev=avg(all_,'policy_ev',match),policy_stress2=avg(all_,'policy_stress2',match),policy_stress3=avg(all_,'policy_stress3',match),
        veto_net=avg(all_,'veto_delta2',skip),avoided=all_['avoided'],missed=all_['missed'],matched_delta=avg(all_,'delta2',match),
        mid=avg(all_,'mid',n),cost=avg(all_,'cost',n),carry=avg(all_,'carry',all_['carry_known']),carry_known=all_['carry_known'],
        win_rate=avg(all_,'wins',n),pf=all_['gains']/all_['losses'] if all_['losses'] else None,drawdown=dd,lcb=lcb,
        frequency=n/len(days) if days else None,coverage=match/all_['baseline'] if all_['baseline'] else None,
        spread=avg(all_,'spread_sum',all_['spread_n']),signature=all_.get('signature'),
        random_matched=all_['random_n'],random_delta=avg(all_,'random_delta2',all_['random_n']),
        cost_sessions={k[5:-2]:dict(n=v,stress2=avg(all_,k[:-2]+'_ev',v)) for k,v in all_.items() if k.startswith('band_') and k.endswith('_n')},
        series=series)

def read(db,key,after=0,symbol='ALL',horizon=0,regime='ALL',holdout=False,now=None,before=None):
    candidates=[dict(r) for r in db.execute('SELECT * FROM mv_candidates WHERE account=? AND server=? ORDER BY id',key)]
    groups=defaultdict(lambda:defaultdict(blank))
    by={c['id']:c for c in candidates}
    sql='SELECT id,day,data FROM mv_daily WHERE account=? AND server=? AND day>=?';args=[*key,after]
    if before is not None:sql+=' AND day<=?';args.append(before)
    for name,v,default in [('symbol',symbol,'ALL'),('horizon',horizon,0),('regime',regime,'ALL')]:
        if v!=default:sql+=' AND '+name+'=?';args.append(v)
    for r in db.execute(sql+' ORDER BY id,day,symbol,horizon,regime',args):
        if holdout:
            c=by[r['id']];start=int(c['registered']//DAY)+8
            # Seven discovery days, then a predeclared every-other-day
            # holdout with a full UTC day embargo for 24h paths.
            if c['cohort']!='forward' or r['day']<start or (r['day']-start)%2 or r['day']>int(now//DAY)-2:continue
        combine(groups[r['id']][r['day']],m.decode(r['data']))
    dirty=db.execute('SELECT COUNT(*) FROM mv_dirty WHERE account=? AND server=?',key).fetchone()[0]
    out=[]
    for c in candidates:
        s=metrics(sorted(groups[c['id']].items()),len(candidates))
        # Ignore account/server from UI.
        out.append(dict(id=c['id'],config=m.decode(c['config']),registered=c['registered'],cohort=c['cohort'],stage=c['stage'],parent=c['parent'],state=c['state'],**s))
    return out,dirty

def rankings(rows,min_n=3):
    # Distinct estimands. All-skip cannot win executed-only; all policy
    # payoffs zero are a control, not a positive-return candidate.
    fields={'executed':('trade_stress2','closed'),'policy':('policy_stress2','matched'),'veto':('veto_net','skip_matched')}
    result={}
    for label,(score,n) in fields.items():
        eligible=[r for r in rows if r['cohort']=='forward' and r['state']!='parked' and r[n]>=min_n and r[score] is not None]
        seen=set();result[label]=[]
        for r in sorted(eligible,key=lambda r:(-r[score],r['id'])):
            sig=r.get('signature') or r['id']
            if sig in seen:continue
            seen.add(sig);result[label].append(r['id'])
    return result

def cycle(db,key,now):
    day=int(now//DAY)
    last=db.execute('SELECT last_cycle FROM mv_registry WHERE account=? AND server=?',key).fetchone()[0]
    if day==last:return
    # Do not choose using today's incomplete block or results not known yet.
    rows,dirty=read(db,key)
    if dirty:return
    # Weekly candidate generation: all-time exploratory score vs strictly
    # future registration; never relabel an old result as forward evidence.
    cohort=[r for r in rows if r['cohort']=='forward' and r['state']!='parked']
    held,_=read(db,key,holdout=True,now=now);held_by={r['id']:r for r in held}
    selection,_=read(db,key,before=day-2) if day%7==0 else ([],0)
    ranked=rankings(selection,30)['policy'];by={r['id']:r for r in cohort}
    for r in cohort:
        h=held_by[r['id']]
        good=(h['closed']>=100 and h['nonoverlap_proxy']>=30 and h['days']>=20 and (h['lcb'] or -1)>0 and (h['policy_stress3'] or -1)>0 and (h['coverage'] or 0)>=.9 and (h['matched_delta'] or -1)>0 and h['random_matched']>=100 and (h['random_delta'] or -1)>0)
        state='research_candidate' if good else 'collecting' if h['days']<20 else 'retest'
        if state!=r['state']:
            db.execute('UPDATE mv_candidates SET state=? WHERE account=? AND server=? AND id=?',(state,*key,r['id']))
            db.execute('INSERT INTO mv_transitions VALUES(?,?,?,?,?,?)',(*key,r['id'],now,state,'daily_cost_stress_and_sample_gate'))
            r['state']=state
    if day%7==0 and len(ranked)>=4:
        # Reclaim research capacity only from mature, non-anchor combinations.
        # Preserve all registration, daily aggregates and rank history.
        if len(cohort)>=MAX_CANDIDATES:
            weak=[r for r in cohort if r['stage']>=2 and held_by[r['id']]['days']>=20
                  and (held_by[r['id']]['policy_stress2'] is None or held_by[r['id']]['policy_stress2']<=0)]
            weak.sort(key=lambda r:(held_by[r['id']]['policy_stress2'] or 0,r['id']))
            for r in weak[:3]:
                db.execute('INSERT OR IGNORE INTO mv_parked VALUES(?,?,?,?,?)',(*key,r['id'],now,'mature_nonpositive_holdout_capacity'))
                db.execute("UPDATE mv_candidates SET state='parked' WHERE account=? AND server=? AND id=?",(*key,r['id']))
                db.execute('INSERT OR IGNORE INTO mv_transitions VALUES(?,?,?,?,?,?)',(*key,r['id'],now,'parked','mature_nonpositive_holdout_capacity'))
                cohort.remove(r);r['state']='parked'
            ranked=[r for r in ranked if by[r]['state']!='parked']
        if len(ranked)<4:
            ranked=[]
    if day%7==0 and len(cohort)<MAX_CANDIDATES and len(ranked)>=4:
        # Top and deterministic rotating mid/lower selections. Every new
        # candidate belongs only to its own future cohort.
        top=ranked[:3];other=ranked[3:];explore=other[(day//7)%len(other)]
        for a in [*top,explore]:
            for b in [*top,explore]:
                ca=by[a]['config'];cb=by[b]['config']
                if a==b or any(ca[k]!=m.DEFAULT[k] and cb[k]!=m.DEFAULT[k] and ca[k]!=cb[k] for k in ca):continue
                c={k:ca[k] if ca[k]!=m.DEFAULT[k] else cb[k] for k in ca}
                if len(cohort)>=MAX_CANDIDATES:break
                if not any(r.get('config')==c and r.get('cohort')=='forward' for r in rows) and not any(r['config']==c for r in cohort):
                    ident=register(db,key,c,now,'forward',max(by[a]['stage'],by[b]['stage'])+1,a+':'+b)
                    rows.append(dict(id=ident));cohort.append(dict(config=c))
    # Save rank and corresponding metrics. Delay next cycle until queue clean.
    rank=rankings([r for r in rows if 'cohort' in r])
    for r in [r for r in rows if 'cohort' in r]:
        compact={k:v for k,v in r.items() if k not in ('series','config')}
        compact['holdout']={k:v for k,v in held_by.get(r['id'],{}).items() if k in ('closed','nonoverlap_proxy','days','policy_stress2','policy_stress3','lcb','matched_delta','random_delta')}
        compact['ranks']={k:ids.index(r['id'])+1 if r['id'] in ids else None for k,ids in rank.items()}
        db.execute('INSERT OR REPLACE INTO mv_history VALUES(?,?,?,?,?,?)',(*key,day,r['id'],now,m.encode(compact)))
    db.execute('UPDATE mv_registry SET last_cycle=? WHERE account=? AND server=?',(day,*key))

def step(db,key,now):
    initialize(db,key,now)
    # Add new anchors prospectively even on already initialized databases.
    # Preserve the existing overall capacity; never overwrite older candidates.
    for tag in m.RRL_SOURCES:
        config=dict(m.DEFAULT,direction=tag)
        if db.execute("SELECT 1 FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND config=?",(*key,m.encode(config))).fetchone():continue
        active=db.execute("SELECT COUNT(*) FROM mv_candidates WHERE account=? AND server=? AND cohort='forward' AND state!='parked'",key).fetchone()[0]
        if active>=MAX_CANDIDATES:break
        register(db,key,config,now,'forward',1)
    # Per-cycle work limit counts dirty blocks, not paths. Old blocks
    # eventually catch up; publish explicit backlog and never claim completeness.
    for r in db.execute('SELECT day FROM mv_dirty WHERE account=? AND server=? ORDER BY day LIMIT 2',key).fetchall():
        block(db,key,r[0])
    cycle(db,key,now)
