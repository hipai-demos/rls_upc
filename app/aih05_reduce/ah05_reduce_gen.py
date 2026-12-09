"""Build the expected transactions and resource schedules for the frozen Reduce image."""
from __future__ import annotations

from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from app.lib.reduce.reduce import (
    Merge2, build_tree, even_stride, op, reg, best_loop, compile_core,
    VARIANTS_PROFILE, make_scheme,
)

PROFILE = "fp32-rne/adjacent-pair-tree/odd-tail-carry/root-plus-zero"
INTERFACE = "udm_reduce_fused_tree_v7"


def fused_last(nodes: list[dict], incoming: list[dict], row_count: int):
    """三值缓存+新结果FDBK；按真实依赖/端口选择节点，不按K套用周期表。"""
    changes, jobs, outgoing, actual_captures = {}, [], [], []
    cache = [None, None, None]
    orientation = ["rx"]*3
    captures, publications, high29_reserved = {}, {}, {}
    rx_capture = {e["cycle"]+3:e for e in incoming}
    outstanding = {n["ident"]:n for n in nodes}
    consumed = set()
    r14 = None
    peak = 0
    pending_rx = None
    rx_busy_clocks={e["cycle"]+d for e in incoming for d in (1,2)}

    def fields(c): return changes.setdefault(c, {})
    def allocate(token, kind, now):
        nonlocal peak
        order = [2,0,1] if kind=="rx" else [0,1,2]
        slot=next((i for i in order if cache[i] is None),None)
        if slot is None:
            if kind=="rx":return None
            raise ValueError(f"融合缓存不足：cycle={now}, value={token}, live={cache}")
        cap=now if kind=="rx" else now+2
        ready=cap+1+(1 if kind=="fp" and slot==2 else 0)
        cache[slot]={"value":token,"capture":cap,"ready":ready,"kind":kind}
        captures[cap,slot]={"value":token,"kind":kind}
        peak=max(peak,sum(x is not None for x in cache))
        return slot

    def location(token,c):
        if token=="zero":return ("zero",None)
        if token==r14:return ("fb",None)
        for i,x in enumerate(cache):
            if x and x["value"]==token and x["ready"]<c:return ("cache",i)
        return None

    end_limit=max(e["cycle"] for e in incoming)+1000
    for c in range(10,end_limit):
        pub=publications.get(c)
        if pub:r14=pub["ident"]
        ready=[]
        for n in outstanding.values():
            a,b=location(n["left"],c),location(n["right"],c)
            if a is None or b is None:continue
            if b[0]=="cache" and c in high29_reserved:continue
            ready.append((n,a,b))
        if ready:
            n,a,b=min(ready,key=lambda x:(x[0]["row"],-x[0]["level"],x[0]["index"]))
            selectors=[]
            for side,(token,loc) in enumerate(zip((n["left"],n["right"]),(a,b))):
                kind,slot=loc
                if kind=="fb":sel=2
                elif kind=="zero":
                    assert side==0
                    fields(c)["h28"]=7;sel=3
                else:
                    fields(c)["h28" if side==0 else "h29"]=4+slot;sel=3
                selectors.append(sel)
                if token!="zero":
                    consumed.add(token)
                    for i,x in enumerate(cache):
                        if x and x["value"]==token:
                            for key in list(captures):
                                if key[0]>=c and captures[key]["value"]==token:del captures[key]
                            cache[i]=None
            fields(c+1)["args"]=tuple(selectors)
            accept=c+2
            job={**n,"core":3,"accept":accept,"sources":[list(a),list(b)]}
            jobs.append(job);publications[accept+6]=job
            del outstanding[n["ident"]]
            if n["ident"].startswith("out:"):
                high29_reserved[accept+7]=n["ident"]
                fields(accept+7)["h29"]=7
                fields(accept+8)["tx1"]=6
                outgoing.append({"cycle":accept+10,"value":n["ident"],"row":n["row"],"column":0,"core":3,"final":True})
        if c in rx_capture:
            assert pending_rx is None,("elastic RX occupied",c)
            pending_rx=rx_capture[c]
        if pending_rx is not None:
            if allocate(pending_rx["value"],"rx",c) is None:
                if c in rx_busy_clocks:raise ValueError(f"接收弹性寄存器不足：{c}")
                fields(c)["h30"]=3
            else:pending_rx=None
        if pub and not pub["ident"].startswith("out:") and pub["ident"] not in consumed:
            allocate(pub["ident"],"fp",c)
        for key,e in list(captures.items()):
            clock,slot=key
            if clock!=c:continue
            kind=e["kind"]
            if kind=="swap":
                fields(c)[f"g{slot}"]=(1,1)
                orientation[slot]="rx"
            elif kind=="rx":
                fields(c)[f"g{slot}"]=(4,1 if orientation[slot]=="fp" else 5)
                orientation[slot]="rx"
                actual_captures.append({"core":3,"cycle":c,"slot":slot,"kind":"rx","value":e["value"],"ready":c+1})
            else:
                fields(c)[f"g{slot}"]=(1 if orientation[slot]=="rx" else 5,4)
                orientation[slot]="fp"
                actual_captures.append({"core":3,"cycle":c,"slot":slot,"kind":"fp","value":e["value"],"ready":c+1+(slot==2)})
                if slot==2:captures[c+1,slot]={"value":e["value"],"kind":"swap"}
            del captures[key]
        if not outstanding and len(outgoing)==row_count and c>=max(e["cycle"] for e in outgoing)+3:
            assert all(x is None for x in cache),cache
            return changes,jobs,outgoing,actual_captures,peak
    raise ValueError("融合排程未完成所有树节点")


def make_plan(rows: int, cols: int) -> tuple[dict,dict]:
    if rows<1 or cols<1:raise ValueError("rows和cols必须为正数")
    stride=even_stride(cols)
    if rows*stride>1024:raise ValueError("单bank容量不足：rows*偶数行stride须<=1024")
    tree=build_tree(rows,cols)
    levels=tree["levels"]
    last=min(levels,3); core_count=max(2,last+1)
    mixed=levels>=4
    changes={i:{} for i in range(core_count)}
    seeds={i:{} for i in range(core_count)}
    jobs,captures,streams=[],[],[]
    receive={};peak=0
    def at(k,c):return changes[k].setdefault(c,{})
    first_read=14 if cols%2==0 else 15
    reads=[{"cycle":first_read+r*cols+c,"address":0x400|r*stride+c,
            "bank":0,"row":r,"column":c,"value":f"x:{r}:{c}","original":True}
           for r in range(rows) for c in range(cols)]
    incoming=[{**e,"cycle":e["cycle"]+2} for e in reads]
    for core in range(core_count):
        seeds[core][8]=reg(1<<16,0x80000)
        zero_mask=sum(1<<i for i in [0,1,3,4,6,7,28])
        if core:zero_mask|=(1<<9)|(1<<10)
        seeds[core][9]=reg(zero_mask,0)
    seeds[0][10]=reg((1<<9)|(1<<10),1)
    seeds[0][11]=reg(1<<11,0x3ff)
    if cols%2==0:
        # 首级没有尾项缓存/规范化时，省去不被读取的零缓存初始化。
        seeds[0]={8:reg(1<<16,0x80000),9:reg((1<<9)|(1<<10),1),10:reg(1<<11,0x3ff)}
    seeds[1][10]=reg(1<<9,1)
    seeds[1][11]=reg(1<<11,0x3fff)
    for e in reads:
        t=e["cycle"]
        at(0,t-3)["agu"]=4 if e["column"]==0 and e["row"]>0 and cols%2 else 3
        at(0,t-2)["tx0"]=4
    for core in range(last+1):
        receive[str(core)]={"duplicate":not (core==3 and mixed),
                           "items":[dict(x) for x in incoming]}
        if core==3 and mixed:
            local_nodes=[n for n in tree["nodes"] if n["level"]>=4]
            ch,jj,out,cc,peak=fused_last(local_nodes,incoming,rows)
            changes[3].update(ch);jobs+=jj;captures+=cc
        else:
            layer=tree["layers"][core]
            norm=layer["normalize"]
            width=layer["width"]
            inputs={(e["row"],e["column"]):e for e in incoming}
            out=[]
            for n in layer["nodes"]:
                r,j=n["row"],n["index"]
                b=inputs[r,0 if norm else 2*j+1]
                accept=b["cycle"]+4
                if not norm:
                    a=inputs[r,2*j]
                    for t in range(a["cycle"]+3,b["cycle"]+3):at(core,t)["args"]=(5,0)
                    at(core,a["cycle"]+3)["args"]=(4,0)
                    at(core,b["cycle"]+3)["args"]=(5,4)
                else:at(core,b["cycle"]+3)["args"]=(3,4)
                jobs.append({**n,"core":core,"accept":accept})
                at(core,accept+8)["tx1"]=6
                out.append({"cycle":accept+10,"value":n["ident"],"row":r,"column":j,"core":core,"final":norm})
            if not norm and width%2:
                for r in range(rows):
                    e=inputs[r,width-1];slot=r%3;cap=e["cycle"]+3
                    source=max(e["cycle"]+7,max(x["cycle"] for x in out if x["row"]==r)+1)
                    at(core,cap)[f"g{slot}"]=(4,5)
                    at(core,source-2)["tx1"]=slot+1
                    captures.append({"core":core,"cycle":cap,"slot":slot,"kind":"tail","value":e["value"],"ready":cap+1})
                    out.append({"cycle":source,"value":e["value"],"row":r,"column":width//2,"core":core,"final":False})
            out.sort(key=lambda x:x["cycle"])
        streams+=out
        # 本模型UPU源DI沿后记录到另一UPU的实际RX接受多一拍；MRD直达另计。
        incoming=[{**e,"cycle":e["cycle"]+1} for e in out] if core<last else out
    final=sorted(incoming,key=lambda x:x["cycle"])
    assert [e["row"] for e in final]==list(range(rows)),final
    assert len(jobs)==rows*cols
    writes=[]
    for e in final:
        at(1,e["cycle"]-3)["agu"]=3
        at(1,e["cycle"]-2)["tx0"]=4
        writes.append({**e,"sample":e["cycle"]+1,"address":0x4000+e["row"],"bank":4,"level":levels+1})
    end=writes[-1]["sample"]
    if end+80>65535:raise ValueError("观察计数超出16位")
    controls={i:{} for i in range(core_count)}
    for core in range(core_count):
        for c in range(8,end+5):
            ch=changes[core].get(c,{})
            high=(7 if core==3 and mixed else 1,ch.get("h30",1),
                  ch.get("h29",3 if core==3 and mixed else 7),
                  ch.get("h28",4 if core==last and not mixed else 3))
            if str(core) not in receive:high=(3,3,3,3)
            groups=[ch.get(f"g{i}",(5,5)) for i in range(3)]
            controls[core][c]=seeds[core].get(c,op(
                tx1=ch.get("tx1",0),tx0=ch.get("tx0",0),high=high,
                g4=(0,*ch.get("args",(0,0))),
                g3=(ch.get("agu",2 if core==1 else 0),5,5),
                g0=(0,*groups[0]),g1=(1,*groups[1]),g2=(0,*groups[2])))
    plan={"interface":INTERFACE,"numerical_profile":PROFILE,"policy":"fused-stream-tree",
          "rows":rows,"cols":cols,"input_num":rows*cols,"input_stride":stride,
          "tree":tree,"trace_values":[v for l in tree["layers"] for row in l["outputs"] for v in row],
          "reads":reads,"writes":writes,"streams":streams,"receive":receive,
          "jobs":sorted(jobs,key=lambda x:(x["core"],x["accept"])),"captures":captures,
          "elastic_rx_holds":[{"core":k,"cycle":c} for k,v in changes.items() for c,f in v.items() if f.get("h30")==3],
          "max_cached_values":peak,"carries":[x for x in captures if x["kind"]=="tail"],
          "final_sample":end,"observe_cend":end+80,
          "resources":{"heavy":core_count,"medm":0,"fadd_cores":list(range(last+1))},
          "last_core":last,"passes":[{"config":10,"end":end}]}
    return plan,controls


def check_timeline(plan: dict, controls: dict) -> None:
    """逐沿符号执行实际选择器；不计算FP答案、不凭树节点数代替实际采用。"""
    count=plan["resources"]["heavy"]
    regs=[{i:(0,False) for i in list(range(15))+[28,29,30,31]} for _ in range(count)]
    fp={(n["core"],n["accept"]):n for n in plan["jobs"]}
    result={}
    rx={k:{e["cycle"]+2:e["value"] for e in info["items"]} for k,info in plan["receive"].items()}
    expected={(0,0):{e["cycle"]:e["address"] for e in plan["reads"]},
              (1,0):{e["cycle"]:e["address"] for e in plan["writes"]}}
    for core in range(count):expected[core,1]={e["cycle"]:e["value"] for e in plan["streams"] if e["core"]==core}
    seen={key:{} for key in expected}
    def add(a,b):
        if a==0:return b
        if b==0:return a
        assert isinstance(a,int) and isinstance(b,int),(a,b)
        return (a+b)&0xffffffff
    for c in range(8,plan["final_sample"]+5):
        for core in range(count):
            old=regs[core];new=old.copy();word=controls[core][c]
            if not word>>75:
                mask,value=(word>>32)&0xffffffff,word&0xffffffff
                for i in old:
                    if mask>>i&1:new[i]=(value,i<15 and i not in (2,5,8,11))
                regs[core]=new;continue
            f=[(word>>(3*(24-i)))&7 for i in range(25)]
            for ch,choice in [(1,f[0]),(0,f[1])]:
                if choice:
                    r=[0,2,5,8,11,28,29,30][choice]
                    assert old[r][1],("invalid TX",core,c,r)
                    assert expected.get((core,ch),{}).get(c+2)==old[r][0],("TX",core,ch,c,old[r],expected.get((core,ch),{}).get(c+2))
                    seen[core,ch][c+2]=old[r][0]
            if old[12][1] and old[13][1]:
                n=fp.get((core,c))
                assert n and (old[12][0],old[13][0])==(0 if n["left"]=="zero" else n["left"],n["right"]),("FADD",core,c,old[12],old[13],n)
                result[core,c+6]=n["ident"]
            else:assert (core,c) not in fp,("missing FADD",core,c)
            for target,a,b,kind in [(2,0,1,"add"),(5,3,4,"or"),(8,6,7,"shift")]:
                valid=old[a][1] and old[b][1];value=old[target][0]
                if valid:
                    if kind=="shift":
                        if old[b][0]==0:value=old[a][0]
                        elif old[a][0]==0:value=0
                        else:raise AssertionError(("bad shift copy",core,c,old[a],old[b]))
                    else:value=add(old[a][0],old[b][0])
                new[target]=(value,valid)
            a,b=old[9],old[10];valid=False;value=old[11][0]
            if f[13]==3 and a[1]:value=add(value,a[0]);valid=True
            elif f[13]==2 and a[1] and b[1] and old[11][1]:
                value=add(value,a[0]*b[0]);valid=True
            elif f[13]==4 and a[1] and b[1] and old[11][1]:
                value=add(add(value,a[0]),b[0]);valid=True
            elif f[13]==0 and a[1] and b[1]:value=add(a[0],b[0]);valid=True
            new[11]=(value,valid)
            if (core,c) in result:new[14]=(result[core,c],True)
            for pos,r in enumerate([31,30,29,28]):
                sel=f[6+pos]
                if sel==1:
                    token=rx.get(str(core),{}).get(c)
                    if r in (31,29) and not plan["receive"].get(str(core),{}).get("duplicate",False):token=None
                    new[r]=(token or 0,token is not None)
                elif sel==7:new[r]=old[14 if r%2 else 11]
                elif sel in (4,5,6):new[r]=old[{4:2,5:5,6:8}[sel]]
            for r,sel in [(12,f[11]),(13,f[12]),(9,f[14]),(10,f[15]),(6,f[17]),(7,f[18]),(3,f[20]),(4,f[21]),(0,f[23]),(1,f[24])]:
                even=r in (0,3,6,9,12)
                if sel==0:new[r]=(0,r==9)
                elif sel==1:new[r]=old[r+1 if even else r-1]
                elif sel==2:new[r]=old[{0:2,1:2,3:5,4:5,6:8,7:8,9:11,10:11,12:14,13:14}[r]]
                elif sel==3:new[r]=old[28 if even else 29]
                elif sel==4:new[r]=old[30 if even else 31]
                elif sel==5 and r==9:new[r]=(old[r][0],True)
            regs[core]=new
    assert expected==seen,("missing TX events",[(k,len(expected[k]),len(seen[k])) for k in expected])


def build_variants(rows, cols, heavy_end):
    """按原有规则合并 Medm 和 Full 两套方案。"""
    schemes = [make_scheme(rows, cols, False), make_scheme(rows, cols, True)]
    end = max([heavy_end] + [scheme[0]["final_sample"] for scheme in schemes])
    return {
        "profile": VARIANTS_PROFILE,
        "rows": rows,
        "cols": cols,
        "implementations": [scheme[0] for scheme in schemes],
        "global_business_end": end,
    }


def make_deployment(rows: int, cols: int) -> tuple[dict, dict]:
    plan, controls = make_plan(rows, cols)
    check_timeline(plan, controls)
    programs = {c:compile_core(controls[c], plan["passes"]) for c in controls}
    plan["programs"] = {str(c):{"cp_count":len(p["cp"]),"dp_count":len(p["dp"]),"loops":p["loops"]} for c,p in programs.items()}
    plan["instruction_count"] = sum(len(p["cp"])+len(p["dp"]) for p in programs.values())+26
    return plan, build_variants(rows, cols, plan["final_sample"])
