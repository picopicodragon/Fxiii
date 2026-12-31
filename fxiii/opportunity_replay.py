"""Independent paper paths, frozen selection and constrained execution research."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import json

from . import decision_research as decisions
from . import continuous as sim, continuous_replay as previous, dynamic_l2 as d
from . import exit_book as law, mt4_bars as mt, codex_research as book

VERSION="dynamic-4"
BASE="ATR_BRACKET"


def legacy_spec(spec):
    return {k:v for k,v in spec.items() if k!="decision"}


def locked(spec,home):
    prior=previous.locked(legacy_spec(spec),home)
    if "decision" in spec or BASE in prior["exits"]:
        prior["decision"]=decisions.options(spec.get("decision",dict(primary="context")),prior["exits"])
        prior["spec"]=spec
    code=sha256(prior["code"].encode()+Path(__file__).read_bytes()+
                Path(decisions.__file__).read_bytes()).hexdigest()
    return dict(prior,version=VERSION,code=code,coverage="panel_both_sides",
                objective="discover",comparison=BASE if BASE in prior["exits"] else None)


def seal(spec,home):
    raw=d.encode(locked(spec,home))
    key=sha256(raw).hexdigest()
    folder=home/"dynamic"/key
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"plan.json"
    if not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError("changed_plan")
    return key


def splits(spec,cfg):
    phases=defaultdict(list)
    for m in sorted(spec["plans"]):
        phase=("validation" if m>=spec["validation"] else "tuning"
               if cfg["tune"] and m>=cfg["tune"] else "training")
        phases[phase].append(m)
    return dict(phases)


def clock(spec,months,phase,cfg,study):
    """Monotone within each independent phase. No deadline on open paths."""
    end=mt.utc_time(mt.period_range(months[-1])[1])
    cutoff=end-cfg["embargo"]*3600
    for j,month in enumerate(months,1):
        src=d.c.load_plan(spec["plans"][month])["source"]
        start,stop=mt.period_range(month)
        frames=mt.month_frames(src["dataset"],month,src.get("volume"),
                               src.get("volume_scope","exact"),src.get("symbols"),True)
        lookup={at:(fs,rows) for at,fs,rows in frames}
        if not lookup or len(lookup)!=len(frames) or any(
                t%3600 or not start<=mt.broker_time(t)<stop for t in lookup):
            raise ValueError("month_clock")
        with ExitStack() as stack:
            readers={}
            for at in range(mt.utc_time(start),mt.utc_time(stop),3600):
                valid=phase=="validation" or at+3600<=cutoff
                if at in lookup:
                    fs,rows=lookup[at]
                elif study.active:
                    fs={}
                    needed={o.symbol for o,_,_,_ in study.active}
                    for s in needed:
                        if s not in readers and s in src.get("symbols",mt.PAIRS):
                            readers[s]=stack.enter_context(mt.reader(src["dataset"],s))
                    rows=previous.carry_rows(readers,needed,at)
                else:
                    continue
                yield at,fs,rows,valid
        print(phase,month,j,len(months),round(100*j/len(months),2),flush=True)
        del lookup,frames


def groups(panel):
    """Only these three fields change the physical path at unit size."""
    shapes=defaultdict(list)
    for i,x in panel.items():
        shapes[x["delay"],x["stop"],x["target"]].append(i)
    return {ids[0]:ids for ids in shapes.values()}


def physical(fs,panel,reps,arms,contexts,fee):
    for s in fs:
        for i in reps:
            for side in (-1,1):
                o=sim.Offer(i,s,side,"raw",False,fs[s]["regime"],0.,panel[i]["delay"],1.)
                for arm in arms:
                    if all(contexts[s].get(k) is not None for k in law.required(arm)):
                        yield o,arm,False,fee,1.


def record(stream,row):
    stream.write(d.encode(row)+b"\n")


def scan(folder,home,plan,phase,months):
    """Shard by disjoint phases only, never by an arbitrary holding cutoff."""
    panel,arms,cfg,extras,_=previous.inputs(legacy_spec(plan["spec"]),home)
    reps=groups(panel)
    study=sim.Study(panel,arms,plan["spec"]["seed"],cfg,plan["fee"])
    study.boundary(phase)
    count=Counter()
    prior={}
    symbol_hours=Counter()
    with TemporaryDirectory(dir=folder) as temp:
        path=Path(temp)/"part"/"ledger.gz"
        path.parent.mkdir()
        with gzip.GzipFile(filename=str(path),mode="wb",compresslevel=2,mtime=0) as stream:
            for at,fs,rows,valid in clock(plan["spec"],months,phase,cfg,study):
                evidence=sim.observe(at,fs,{})
                contexts={s:sim.context(r,extras.get(str(at),{}).get(s),prior.get(s))
                          for s,r in evidence.items()}
                prior={s:r["volume"].get("H1") for s,r in evidence.items()}
                orders=[]
                if valid:
                    symbol_hours.update(fs.keys())
                    count["panel_paths"]+=len(fs)*len(panel)*2*len(arms)
                    count["unique_paths"]+=len(fs)*len(reps)*2*len(arms)
                    orders=list(physical(fs,panel,reps,arms,contexts,study.fee))
                    count["attempted"]+=len(orders)
                # Same fills, gaps, partial exits and stops as paper replay. Never fund these.
                events=study.process(at,fs,rows,contexts,orders,learn=False,matched=False)
                for e in events:
                    count[e.get("status","closed" if e.get("closed") else "partial")]+=1
                record(stream,dict(at=at,fs=fs,valid=valid,events=events))
            live=[(p.decision,o.symbol,o.side,o.i,p.arm,p.opened,p.remaining,p.realized)
                  for o,p,_,_ in study.active]
            count["censored"]=len(live)
            count["missing_evidence"]=count["unique_paths"]-count["attempted"]
            if count["attempted"]!=sum(count[k] for k in ("closed","missing_entry","unresolved","censored")):
                raise ValueError("path_balance")
            record(stream,dict(censored=live))
        summary=dict(plan=folder.name,phase=phase,counts=count,symbol_hours=symbol_hours,
                     sha=d.digest_file(path),months=months)
        (path.parent/"manifest.json").write_bytes(d.encode(summary))
        path.parent.rename(folder/phase)
    return summary


def shard(folder,phase,months):
    directory=folder/phase
    info=book.read(directory/"manifest.json")
    if (info["months"]!=months or info["plan"]!=folder.name or info["phase"]!=phase or
            d.digest_file(directory/"ledger.gz")!=info["sha"]):
        raise ValueError("changed_shard")
    return info


def records(path):
    with gzip.open(path,"rb") as f:
        for line in f:
            yield json.loads(line)

def classify(at,fs,panel,seed,cfg,learned):
    """Apply eligibility as a label. Currency conversion belongs to the account."""
    evidence=sim.observe(at,fs,learned)
    reasons=Counter()
    eligible={(o.symbol,o.side,o.i):o for o in sim.options(
        at,evidence,panel,seed,cfg["rules"],reasons,research=True)}
    tags={}
    for s,r in evidence.items():
        for side in (-1,1):
            for i,x in panel.items():
                k=(s,side,i)
                signal=r["votes"].get(x["signal"])
                relation=("missing" if signal is None else "neutral" if not signal else
                          "agree" if signal==side else "oppose")
                volume=r["volume"].get(x.get("volume_tf","H1"))
                tags[k]=(i,r["regime"],relation,mt.aligned(r["frames"],side,"aligned"),
                         "unknown" if volume is None else "high" if volume>1 else "low",
                         k in eligible)
    return evidence,tags,eligible,reasons


def accumulate(counter,status,net):
    counter[status]+=1
    if status=="closed":
        counter.update(net_bp=net,square=net*net,wins=int(net>0),losses=int(net<0),
                       positive_bp=max(net,0.),negative_bp=min(net,0.))


def estimate(values,fee):
    n=values["closed"]
    attempts=n+sum(values[k] for k in ("missing_entry","unresolved","censored"))
    out=dict(values,coverage=n/attempts if attempts else None)
    if n:
        mean=values["net_bp"]/n
        out.update(mean=mean,stress=mean-2*fee)
        if n>1:
            variance=max(0.,(values["square"]-n*mean*mean)/(n-1))
            out["lower"]=mean-2*sqrt(variance/n)
    return out


METHODS=("context","pooled","prior")


class Research:
    def __init__(self,plan,inputs,model=None):
        panel,arms,cfg,extras,_=inputs
        self.panel,self.arms,self.cfg,self.extras=panel,arms,cfg,extras
        self.spec=plan["spec"]
        self.fee=plan["fee"]+cfg["slippage_bp"]
        self.groups=groups(panel)
        self.reps={i:g for g,ids in self.groups.items() for i in ids}
        self.online=sim.Memory()
        self.model=model
        self.cells=defaultdict(Counter)
        self.status=defaultdict(Counter)
        self.unique_status=defaultdict(Counter)
        self.physical=defaultdict(Counter)
        self.methods=defaultdict(Counter)
        self.previous={}
        self.prior={}
        self.pending={}
        self.counts=Counter()
        self.paired=defaultdict(Counter)
        self.primary=plan.get("decision",{}).get("primary","context")
        self.trial=None
        if "decision" in plan:
            self.trial=decisions.Trial(plan["decision"],cfg["minimum"],self.fee,decisions.CONTROL_SEED,
                                       None if model is None else model["decision"])

    def decision(self,at,fs,valid):
        # Only closed training labels reach the online signal. No validation updates.
        learned=self.online.learned() if self.model is None else self.model["learned"]
        evidence,tags,eligible,reasons=classify(at,fs,self.panel,self.spec["seed"],self.cfg,learned)
        ctx={s:sim.context(r,self.extras.get(str(at),{}).get(s),self.prior.get(s))
             for s,r in evidence.items()}
        self.prior={s:r["volume"].get("H1") for s,r in evidence.items()}
        if not valid or not fs:
            return dict(at=at,reason="embargo" if not valid else "no_input",choices={})
        available={s:tuple(a for a in self.arms if all(
            ctx[s].get(f) is not None for f in law.required(a))) for s in fs}
        choices={}
        facts={}
        if self.trial:
            for s,row in evidence.items():
                for side in (-1,1):
                    f=decisions.features(at,row,side,self.fee)
                    facts[s,side]=dict(f,symbol=s)
                self.trial.margins[f["cost"]]+=1
        if self.model is not None:
            before=self.previous.copy()
            choices=self.choose(tags,eligible,available,reasons)
            if self.trial:
                self.trial.choose(self,at,eligible,available,facts,choices,tags,before)
        reason="training" if self.model is None else (
            "select" if self.primary in choices else "pass" if eligible else "outside")
        self.counts[reason]+=1
        self.counts.update(hypotheses=len(tags)*len(self.arms),
                           outside_offers=len(tags)-len(eligible))
        for s in fs:
            for side in (-1,1):
                for rep,ids in self.groups.items():
                    entries=[tags[s,side,i] for i in ids]
                    for arm in self.arms:
                        if arm not in available[s]:
                            self.counts["unavailable"]+=len(ids)
                            self.physical[arm]["missing_evidence"]+=1
                    if available[s]:
                        self.pending[at,s,side,rep]=dict(entries=entries,choices=choices,
                            expected=available[s],done={},partial=Counter(),
                            facts=facts.get((s,side)),usable={},
                            votes={self.panel[t[0]]["signal"]+"/"+t[2] for t in entries if t[-1]})
        return dict(at=at,l1=evidence,choices=choices,reason=reason,filters=reasons,
                    eligible=len(eligible),outside=len(tags)-len(eligible))

    def choose(self,tags,eligible,available,reasons):
        choices={}
        for key,o in eligible.items():
            tag=tags[key]
            for arm in available[o.symbol]:
                for method in METHODS:
                    switch=self.cfg["switch_bp"] if self.previous.get(method) not in (
                        None,(o.i,arm)) else 0.
                    if method=="prior":
                        if arm!=(BASE if BASE in self.arms else self.arms[0]):
                            continue
                        score=o.score
                    else:
                        k=(tag if method=="context" else (o.i,),arm)
                        item=self.model["scores"].get(k)
                        if item is None or item.get("closed",0)<self.cfg["minimum"]:
                            reasons[method+"_insufficient"]+=1
                            continue
                        if item["lower"]<=switch:
                            reasons[method+"_pass"]+=1
                            continue
                        score=item["lower"]-switch
                    # Do not let a directional prior veto contrary evidence.
                    rank=(score,o.score,-o.i,o.symbol,o.side,arm)
                    if method not in choices or rank>choices[method]["rank"]:
                        choices[method]=dict(offer=o.__dict__,arm=arm,rank=rank,switch=switch)
        for method in METHODS:
            if method in choices:
                self.previous[method]=(choices[method]["offer"]["i"],choices[method]["arm"])
            else:
                self.methods[method]["pass"]+=1
        return choices

    def finish(self,key,arm,status,net=None,learn=True,touched=False):
        at,s,side,rep=key
        group=self.pending[key]
        if arm not in group["expected"] or arm in group["done"]:
            raise ValueError("duplicate_label")
        group["done"][arm]=net
        if self.trial and learn and net is not None:
            group["usable"][arm]=net
        if self.trial and self.model is not None:
            self.trial.audit(key,group,arm,status,net,touched)
        accumulate(self.physical[arm],status,net)
        choices=group["choices"]
        matches={}
        for name,c in choices.items():
            o=c["offer"]
            if (o["symbol"],o["side"],self.reps[o["i"]],c["arm"])==(s,side,rep,arm):
                matches[name]=o["i"]
                value=net-c["switch"] if net is not None else None
                accumulate(self.methods[name],status,value)
                if self.trial:
                    self.trial.finish(at,name,c,value,status)
        if self.model is None and arm==BASE and learn and net is not None:
            self.online.direction[s].append(side*(net+self.fee))
        if self.model is not None:
            # A path shared by an eligible and a filtered hypothesis is actionable.
            # Count it once, even if multiple allocation variants describe it.
            kind=("selected" if self.primary in matches else
                  "outside" if not any(t[-1] for t in group["entries"]) else
                  "alternative" if self.primary in choices else "pass")
            accumulate(self.unique_status[kind],status,net)
        for tag in group["entries"]:
            self.counts[status]+=1
            if self.model is None and not learn and net is not None:
                outcome,value="embargo",None
            else:
                outcome,value=status,net
            accumulate(self.cells[tag,arm],outcome,value)
            if tag[-1]:
                accumulate(self.cells[(tag[0],),arm],outcome,value)
            if self.model is not None:
                label=("outside" if not tag[-1] else "pass" if self.primary not in choices
                       else "selected" if matches.get(self.primary)==tag[0]
                       else "equivalent" if self.primary in matches else "alternative")
                accumulate(self.status[label],status,net)
        if len(group["done"])==len(group["expected"]):
            if self.trial and self.model is None:
                self.trial.learn(key,group)
            control=group["done"].get(BASE)
            if control is not None:
                for a,v in group["done"].items():
                    if v is not None and a!=BASE:
                        self.paired[a].update(n=1,delta_bp=v-control,better=int(v>control))
            del self.pending[key]

    def settle(self,row):
        if "censored" in row:
            for at,s,side,i,arm,*_ in row["censored"]:
                self.finish((at,s,side,i),arm,"censored")
            if self.pending:
                raise ValueError("incomplete_ledger")
            return
        for e in row["events"]:
            status=e.get("status")
            if status=="entry":
                continue
            at=row["at"] if status=="missing_entry" else e["opened"]//3600*3600
            key=at,e["symbol"],e["side"],e["id"]
            arm=e["arm"]
            if status:
                self.finish(key,arm,status)
            else:
                if e.get("branch"):
                    self.counts["exit_branch/"+e["branch"]]+=1
                part=self.pending[key]["partial"]
                part[arm]+=e["bp"]
                if e["closed"]:
                    self.finish(key,arm,"closed",part[arm],row["valid"],
                                bool(e.get("gap_minutes") or e.get("entry_delay") or e.get("window_gaps")))

    def report(self):
        if self.pending or self.counts["hypotheses"]!=sum(self.counts[k] for k in
                ("unavailable","closed","missing_entry","unresolved","censored")):
            raise ValueError("hypothesis_balance")
        def stats(table):
            return {k:estimate(v,self.fee) for k,v in table.items()}
        # These are ex-post opportunity diagnostics, never dollar account returns.
        wins=sum(x["wins"] for x in self.unique_status.values())
        selected=self.unique_status.get("selected",Counter())["wins"]
        return dict(counts=self.counts,by_exit=stats(self.physical),selection=stats(self.status),
                    distinct=stats(self.unique_status),missed_positive_paths=wins-selected,
                    positive_capture=selected/wins if wins else None,
                    completion=self.counts["closed"]/self.counts["hypotheses"]
                    if self.counts["hypotheses"] else None,
                    methods=stats(self.methods),vs_bracket=dict(self.paired),
                    **({"decision":self.trial.report()} if self.trial else {}))

    def export(self):
        return dict(learned=self.online.learned(),
                    **({"decision":self.trial.export()} if self.trial and self.model is None else {}),
                    cells=[[tag,a,estimate(v,self.fee)] for (tag,a),v in self.cells.items()])


def restore(data):
    return dict(learned=data["learned"],decision=data.get("decision"),
                scores={(tuple(k),a):v for k,a,v in data["cells"] if k[-1] is True or len(k)==1})

def analyze(folder,phase,plan,inputs,stream,model=None):
    research=Research(plan,inputs,model)
    for row in records(folder/phase/"ledger.gz"):
        if "at" in row:
            # Choices are finalized before this hour's outcomes can enter any statistics.
            decision=research.decision(row["at"],row["fs"],row["valid"])
            if row["fs"]:
                record(stream,dict(decision,phase=phase))
        research.settle(row)
    return research


def write(directory,name,data):
    (directory/name).write_bytes(d.encode(data))
    return d.digest_file(directory/name)


def verify(path,expected):
    if d.digest_file(path)!=expected:
        raise ValueError("changed_artifact")


def mine(folder,plan,inputs,manifest):
    with TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"fit"
        dest.mkdir()
        # Training cells contain exactly the decisions made with information available then.
        with gzip.open(dest/"training.gz","wb",compresslevel=2) as out:
            train=analyze(folder,"training",plan,inputs,out)
        info=dict(plan=folder.name,source=manifest["training"]["sha"],
                  trace=d.digest_file(dest/"training.gz"),summary=train.report(),
                  model=write(dest,"model.json",train.export()))
        write(dest,"fit.json",info)
        dest.rename(folder/"fit")


def select(folder,plan,inputs,manifest,fit):
    model=restore(book.read(folder/"fit/model.json"))
    with TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"result"
        dest.mkdir()
        phases={}
        cells={}
        with gzip.GzipFile(filename=str(dest/"decisions.jsonl.gz"),mode="wb",
                           compresslevel=2,mtime=0) as out:
            for phase in ("tuning","validation"):
                if phase in manifest:
                    study=analyze(folder,phase,plan,inputs,out,model)
                    phases[phase]=study.report()
                    cells[phase]=write(dest,phase+".json",study.export()["cells"])
        write(dest,"summary.json",dict(plan=folder.name,version=VERSION,
              hypothesis=plan["spec"]["hypothesis"],execution=False,dispatch=False,
              independent=False,total_net=None,scan=manifest,phases=phases,cells=cells,
              fit=d.digest_file(folder/"fit/fit.json"),
              trace=d.digest_file(dest/"decisions.jsonl.gz")))
        dest.rename(folder/"result")


def portfolio(folder,plan,inputs,months):
    """Replay frozen choices only. A rejection here never removes a discovery path."""
    panel,arms,cfg,extras,_=inputs
    study=sim.Study(panel,arms,plan["spec"]["seed"],cfg,plan["fee"])
    study.boundary("validation")
    decisions=(r for r in records(folder/"result/decisions.jsonl.gz") if r["phase"]=="validation")
    with TemporaryDirectory(dir=folder) as tmp:
        dest=Path(tmp)/"account"
        dest.mkdir()
        with gzip.open(dest/"orders.gz","wb",compresslevel=2) as out:
            for at,fs,rows,_ in clock(plan["spec"],months,"validation",cfg,study):
                row=next(decisions,None) if fs else None
                if fs and (not row or row["at"]!=at):
                    raise ValueError("different_selection_clock")
                data=sim.observe(at,fs,{})
                ctx={s:sim.context(r,extras.get(str(at),{}).get(s),study.prior.get(s))
                     for s,r in data.items()}
                study.prior={s:r["volume"].get("H1") for s,r in data.items()}
                b=study.account
                day=mt.broker_time(at)//86400
                if b.day!=day:
                    b.day,b.opening=day,b.equity
                primary=plan.get("decision",{}).get("primary","context")
                choice=row["choices"].get(primary) if row else None
                reason="pass" if row else "silent"
                orders=[]
                if study.blocked:
                    reason="unresolved_account"
                elif study.active:
                    reason="occupied"
                elif choice:
                    offer=sim.Offer(**choice["offer"])
                    arm=choice["arm"]
                    fee=study.fee+(cfg["switch_bp"] if study.previous not in
                                   (None,(offer.i,arm)) else 0.)
                    r=data[offer.symbol]
                    lots=sim.admission(b,offer,panel[offer.i],r,fee,arm) if r["fx"] else None
                    if lots:
                        orders.append((offer,arm,True,fee,lots))
                        reason="submit"
                    else:
                        reason="allocation" if r["fx"] else "conversion"
                study.counts[reason]+=1
                events=study.process(at,fs,rows,ctx,orders,learn=False)
                record(out,dict(at=at,reason=reason,choice=choice,events=events,equity=b.equity))
        write(dest,"account.json",dict(plan=folder.name,execution=False,dispatch=False,
              result=d.digest_file(folder/"result/summary.json"),
              trace=d.digest_file(dest/"orders.gz"),validation=study.summary()))
        dest.rename(folder/"account")


def verify_fit(folder,manifest):
    fit=book.read(folder/"fit/fit.json")
    if fit["plan"]!=folder.name or fit["source"]!=manifest["training"]["sha"]:
        raise ValueError("fit_source")
    verify(folder/"fit/model.json",fit["model"])
    verify(folder/"fit/training.gz",fit["trace"])
    return fit


def review(result,summary,settings,*,check_shards=True):
    folder=result.parent
    if (settings["version"]!=VERSION or summary["plan"]!=folder.name
            or settings["execution"] or settings["dispatch"] or summary["version"]!=VERSION
            or summary["independent"] is not False):
        raise ValueError("discovery_archive")
    if check_shards:
        expected=splits(settings["spec"],dict(tune=settings["spec"].get("meta",{}).get("tune")))
        if {p:i["months"] for p,i in summary["scan"].items()}!=expected:
            raise ValueError("missing_phase")
        for phase,info in summary["scan"].items():
            if phase not in ("training","tuning","validation") or shard(
                    folder,phase,info["months"])!=info:
                raise ValueError("changed_scan")
    verify(folder/"fit/fit.json",summary["fit"])
    verify_fit(folder,summary["scan"])
    for phase,key in summary["cells"].items():
        if phase not in ("tuning","validation"):
            raise ValueError("phase")
        verify(result/(phase+".json"),key)
    challenges=["used_period","missing_swap","overlapping_paths","multiple_comparisons"]
    account=None
    if (folder/"account").exists():
        account=book.read(folder/"account/account.json")
        if (account["plan"]!=folder.name or account["execution"] or account["dispatch"]
                or account["result"]!=d.digest_file(result/"summary.json")):
            raise ValueError("account_source")
        verify(folder/"account/orders.gz",account["trace"])
        if not account["validation"]["eligible_for_comparison"]:
            challenges.append("incomplete_or_no_trades")
    # Surface hypotheses, including excluded scopes. Validation outcomes never
    # determine the shortlist or the deployed settings.
    raw=book.read(folder/"fit/model.json")["cells"]
    val={(tuple(k),a):v for k,a,v in book.read(result/"validation.json")}
    examples={}
    for inside in (False,True):
        items=[(v["lower"],k,a,v) for k,a,v in raw if len(k)>1 and k[-1]==inside
               and "lower" in v]
        items.sort(key=lambda z:-z[0])
        examples["eligible" if inside else "outside"]=[
            dict(cell=k,exit=a,training=v,validation=val.get((tuple(k),a)))
            for _,k,a,v in items[:20]]
    return dict(summary=summary,discovery=examples,account=account,execution=False,
                sha256=d.digest_file(result/"summary.json"),challenges=challenges,
                candidates=settings["candidates"],meta_review=None)


def run(folder,home,plan,stage,workers):
    if stage not in ("scan","mine","select","account","all") or type(workers)!=int or not 1<=workers<=3:
        raise ValueError("discovery_options")
    spec=plan["spec"]
    if d.encode(plan)!=d.encode(locked(spec,home)):
        raise ValueError("different_engine")
    inputs=previous.inputs(legacy_spec(spec),home)
    phases=splits(spec,inputs[2])
    if plan["execution"] or plan["dispatch"]:
        raise ValueError("research_only")
    # Each stage is a stopping point. Reuse completed predecessors after verification.
    jobs=[(folder,home,plan,p,months) for p,months in phases.items() if not (folder/p).exists()]
    if workers>1 and jobs:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs))) as pool:
            work=[pool.submit(scan,*args) for args in jobs]
            for job in work:
                job.result()
    else:
        for args in jobs:
            scan(*args)
    manifest={p:shard(folder,p,m) for p,m in phases.items()}
    if stage=="scan":
        return folder
    if not (folder/"fit").exists():
        mine(folder,plan,inputs,manifest)
    fit=verify_fit(folder,manifest)
    if stage=="mine":
        return folder/"fit"
    result=folder/"result"
    if not result.exists():
        select(folder,plan,inputs,manifest,fit)
    summary=book.read(result/"summary.json")
    if (summary["scan"]!=manifest or summary["plan"]!=folder.name or
            summary["hypothesis"]!=spec["hypothesis"] or summary["execution"] or summary["dispatch"]):
        raise ValueError("selection_source")
    verify(result/"decisions.jsonl.gz",summary["trace"])
    review(result,summary,plan,check_shards=False)
    if stage in ("account","all") and not (folder/"account").exists():
        portfolio(folder,plan,inputs,phases["validation"])
    return result
