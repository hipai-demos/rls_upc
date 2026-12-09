"""固定相邻树FP32行求和与Medm核心后端，源自AH05既有实现。
2026-11-09：公共逻辑树、排程与生成移入库；保留原数值与默认程序。
不读取输入数值，不导入任何case，不以生成成功代替模型验收。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

PROFILE = "fp32-rne/adjacent-pair-tree/odd-tail-carry/root-plus-zero"
INTERFACE = "reduce_sum_fp32_tree/medm/v1"
VARIANTS_PROFILE = "ah05-three-upt-v8"
POOL = (0, 1, 2, 4, 5, 7)


def even_stride(width: int) -> int:
    return (width + 1) // 2 * 2


@dataclass(frozen=True)
class Merge2:
    ident: str
    row: int
    level: int
    index: int
    left: str
    right: str


def build_tree(rows: int, cols: int) -> dict:
    """纯逻辑组合；尾项沿边上送，不增加伪加法，也不依赖任何UPU数。"""
    if rows < 1 or cols < 1:
        raise ValueError("rows和cols必须为正数")
    current = [[f"x:{r}:{c}" for c in range(cols)] for r in range(rows)]
    layers, nodes = [], []
    width, level = cols, 0
    while width > 1:
        level += 1
        outputs, layer_nodes = [], []
        for r, values in enumerate(current):
            out = []
            for j in range(0, width, 2):
                if j + 1 == width:
                    out.append(values[j])
                else:
                    n = Merge2(f"m:{r}:{level}:{j//2}", r, level, j//2,
                               values[j], values[j+1])
                    nodes.append(n)
                    layer_nodes.append(n)
                    out.append(n.ident)
            outputs.append(out)
        layers.append({"level": level, "width": width, "inputs": current,
                       "outputs": outputs, "nodes": [asdict(n) for n in layer_nodes],
                       "normalize": False})
        current, width = outputs, (width + 1) // 2
    final = []
    for r in range(rows):
        n = Merge2(f"out:{r}", r, level+1, 0, "zero", current[r][0])
        nodes.append(n)
        final.append(n)
    layers.append({"level": level+1, "width": 1, "inputs": current,
                   "outputs": [[n.ident] for n in final],
                   "nodes": [asdict(n) for n in final], "normalize": True})
    assert len(nodes) == rows * cols
    return {"rows": rows, "cols": cols, "levels": level,
            "nodes": [asdict(n) for n in nodes], "layers": layers}


def op(tx1=0, tx0=0, high=(1, 1, 7, 3), g4=(0, 0, 0),
       g3=(0, 5, 5), g2=(0, 5, 5), g1=(1, 5, 5), g0=(0, 5, 5)) -> int:
    fields = [tx1, tx0, 0, 0, 0, 0, *high, *g4, *g3, *g2, *g1, *g0]
    assert len(fields) == 25 and all(0 <= x < 8 for x in fields)
    word = 1
    for value in fields:
        word = word << 3 | value
    return word


def reg(mask: int, value: int) -> int:
    return mask << 32 | (value & 0xffffffff)


def best_loop(controls: dict, start: int, end: int):
    best = None
    for p in range(1, min(128, (end-start)//3)+1):
        run = 0
        for t in range(start, end-p+1):
            a, b = controls[t], controls[t+p]
            if a >> 75 and b >> 75 and a == b: run += 1
            else: run = 0
            length = (run+p)//p*p
            first = t-run+1
            if length >= 3*p and length >= 8 and first >= start and all(controls[x] >> 75 for x in range(first-4, first)):
                saving = length-p
                if best is None or saving > best[0]: best = (saving, first, p, length)
    return best


def compile_core(controls: dict, passes: list[dict]) -> dict:
    dp, lookup = [op(high=(1,1,7,3),g3=(0,5,5))], {}
    lookup[dp[0]] = 0
    def index(word):
        if word not in lookup: lookup[word] = len(dp); dp.append(word)
        return lookup[word]
    cp = [{"kind":"reg","addr":2,"value":0x100,"dp":0}, {"kind":"wait","dp":0}]
    loops = {}
    for phase in passes:
        found = best_loop(controls, phase["config"]+5, phase["end"])
        if found:
            _, first, period, length = found
            loops[first-4] = (first, period, length)
    t, end = min(controls), max(controls)
    while t <= end:
        if t in loops:
            first, period, length = loops[t]
            for j,(addr,value) in enumerate([(1,1),(11,0),(12,length-3),(13,"CntMisc_cfg0[15:0]")]):
                cp.append({"kind":"reg","addr":addr,"value":value,"dp":index(controls[t+j])})
            body_pc = len(cp)
            for j in range(period):
                cp.append({"kind":"branch" if j == period-1 else "step", "target":body_pc,
                           "dp":index(controls[first+j])})
            t = first+length
        else:
            cp.append({"kind":"step","dp":index(controls[t])}); t += 1
    cp.append({"kind":"halt","dp":0})
    if len(cp)>1024 or len(dp)>1024:
        raise ValueError(f"指令容量不足：CP={len(cp)} DP={len(dp)}")
    return {"cp":cp,"dp":dp,"loops":[{"start":a,"period":p,"span":n} for a,p,n in loops.values()]}


def mreg(dst:int,value:int,src:int=0)->int:
    return (src<<37)|(dst<<32)|(value&0xffffffff)

def mop(func=63,w0=3,w2=3,w5=3,r0=3,r1=3,stat=0,n0=0,n1=0,target=0)->int:
    fields=[w5,3,3,w2,3,w0,3,3,3,3,r1,r0]
    regf=0
    for x in fields:regf=regf<<3|x
    return (1<<63)|(stat<<61)|(n0<<59)|(n1<<57)|(target<<48)|(((63<<6)|func)<<36)|regf

def medm_schedule(nodes:list[dict],incoming:list[dict],core:int)->dict:
    needed={t for n in nodes for t in (n["left"],n["right"]) if t!="zero"}
    internal={n["ident"] for n in nodes}
    pending={n["ident"]:dict(n) for n in nodes}
    captures={}
    for e in incoming:
        c=e["cycle"]+2
        captures.setdefault(c,[]).append(e)
    occupied={};ephemeral={};pub={};words={};jobs=[];out=[];writes=[];peak=0
    def allocate(token,clock):
        nonlocal peak
        r=next((r for r in POOL if r not in occupied),None)
        if r is None:raise ValueError(f"Medm GPR容量不足：core={core} cycle={clock} value={token}")
        occupied[r]={"value":token,"ready":clock}
        peak=max(peak,len(occupied));return r
    last_capture=max(captures,default=17)
    for c in range(17,last_capture+2000):
        for r,end in list(ephemeral.items()):
            if end<=c:occupied.pop(r,None);del ephemeral[r]
        location={x["value"]:r for r,x in occupied.items() if x["ready"]<c}
        location["zero"]=6
        ready=[n for n in pending.values() if n["left"] in location and n["right"] in location]
        func=63;r0=r1=3;w0=w2=w5=3
        if ready:
            n=min(ready,key=lambda n:(n["row"],-n["level"],n["index"]))
            r0,r1=location[n["left"]],location[n["right"]]
            job={**n,"core":core,"accept":c,"left_reg":r0,"right_reg":r1,"result_reg":3}
            jobs.append(job);pub[c+6]=job
            for token,r in [(n["left"],r0),(n["right"],r1)]:
                if token!="zero":occupied.pop(r);ephemeral.pop(r,None)
            del pending[n["ident"]];func=32
            out.append({"cycle":c+8,"core":core,"value":n["ident"],"row":n["row"],"level":n["level"]})
        if c in pub:
            n=pub.pop(c)
            if n["ident"] in needed:
                w0=allocate(n["ident"],c);n["result_reg"]=w0
                writes.append({"cycle":c,"reg":w0,"value":n["ident"],"kind":"fpu"})
        for e in captures.get(c,[]):
            target=allocate(e["value"],c)
            if e["channel"]==0:w2=target
            else:w5=target
            writes.append({"cycle":c,"reg":target,"value":e["value"],"kind":"rx","channel":e["channel"]})
            if e["value"] not in needed:ephemeral[target]=c+1
        words[c]=mop(func,w0,w2,w5,r0,r1)
        if not pending and not pub and c>=max(last_capture,max((x["cycle"] for x in out),default=c))+4:
            break
    else:raise ValueError("Medm排程未收敛")
    assert len(jobs)==len(nodes)
    return {"core":core,"nodes":nodes,"incoming":incoming,"jobs":jobs,"out":out,"writes":writes,"words":words,"peak_gpr":peak}

def check_medm_machine(machine):
    """独立按实际读写字段做符号执行；FP只传播节点身份，不生成数值答案。"""
    regs={r:("zero" if r==6 else None) for r in range(8)}
    capture={}
    for e in machine["incoming"]:capture[e["cycle"]+2,e["channel"]]=e["value"]
    fire={n["accept"]:n for n in machine["jobs"]}
    pub={n["accept"]+6:n["ident"] for n in machine["jobs"]}
    for c,w in machine["words"].items():
        fields=[(w>>(3*(11-i)))&7 for i in range(12)]
        func=(w>>36)&63
        if func==32:
            n=fire[c]
            assert (regs[fields[11]],regs[fields[10]])==(n["left"],n["right"]),(machine["core"],c,n,regs)
        else:assert c not in fire
        writes={}
        for target,value in [(fields[5],pub.get(c)),(fields[3],capture.get((c,0))),(fields[0],capture.get((c,1)))]:
            if value is not None:
                assert target not in writes,("valid GPR write collision",c,target)
                writes[target]=value
        for target in fields[:6]:
            if target not in writes:regs[target]=None
        regs.update(writes)
        assert regs[6]=="zero",("valid zero overwritten",c)

def best_mloop(words):
    best=None;start,end=min(words),max(words)
    for period in range(1,min(128,(end-start)//3)+1):
        run=0
        for t in range(start,end-period+1):
            run=run+1 if words[t]==words[t+period] else 0
            length=(run+period)//period*period
            first=t-run+1
            p=period
            if p==1:p=2;length=length//2*2
            if length>=3*p and length>=16 and (best is None or length-p>best[0]):
                best=(length-p,first,p,length)
    return best

def compile_medm(machine:dict)->dict:
    words=machine["words"];found=best_mloop(words)
    cend=found[1]+found[3]-1-20 if found else 0
    code=[mreg(3,0x4001),mop(stat=1,n0=1,n1=3),
          mreg(5,0),mreg(15,8),mreg(13,0xce55),
          mop(w2=6),mreg(13,0xcefe),mop(),
          mreg(13,0xcefe),mreg(3,1),mreg(0,cend<<16),
          ("misc" if found else mreg(2,0))]
    first,period,span=found[1:] if found else (-1,0,0)
    c=min(words)
    while c<=max(words):
        if c==first:
            pc=len(code);exit_pc=pc+period
            for j in range(period):
                w=words[first+j]
                if j==period-2:
                    w=(w&((1<<48)-1))|(1<<63)|(1<<61)|(2<<57)|(exit_pc<<48)
                elif j==period-1:
                    w=(w&((1<<48)-1))|(1<<63)|(2<<59)|(pc<<48)
                code.append(w)
            c=first+span-1  # exit executes the original last phase once
            code.append(words[c]);c+=1
        else:code.append(words[c]);c+=1
    code.append(mop(n0=1,n1=1))
    if len(code)>512:raise ValueError(f"Medm分支/程序容量不足：{len(code)}>512")
    return {"code":code,"loop":None if not found else {"first":first,"period":period,"span":span,"counter_end":cend,
                                                      "body_pc":pc,"exit_pc":exit_pc}}

def make_lane(tree,cols,start,stop,lane,input_bank,output_bank,read_port,write_port,cut,
              input_offset=0,output_offset=0):
    if start==stop:return None
    readcore=2*lane;filtercore=readcore+1;front=4+2*lane;back=front+1
    stride=even_stride(cols)
    reads=[{"cycle":14+(r-start)*cols+c,"address":(1<<(10+input_bank))|(input_offset+(r-start)*stride+c),
            "row":r,"column":c,"value":f"x:{r}:{c}","core":readcore,"port":read_port,"bank":input_bank}
           for r in range(start,stop) for c in range(cols)]
    nodes=[n for n in tree["nodes"] if start<=n["row"]<stop]
    a_nodes=[n for n in nodes if n["level"]<=cut]
    b_nodes=[n for n in nodes if n["level"]>cut]
    raw=[{**e,"cycle":e["cycle"]+2,"channel":0} for e in reads]
    a=medm_schedule(a_nodes,raw,front) if a_nodes else None
    b_input=([{**e,"cycle":e["cycle"]+1,"channel":0} for e in a["out"]] if a else raw)
    b_ids={n["ident"] for n in b_nodes}
    raw_needed={t for n in b_nodes for t in (n["left"],n["right"]) if t.startswith("x:")} if a else set()
    carry=[{**e,"cycle":e["cycle"]+7,"core":readcore} for e in reads if e["value"] in raw_needed]
    b_input += [{**e,"cycle":e["cycle"]+1,"channel":1} for e in carry]
    b=medm_schedule(b_nodes,b_input,back)
    direct=all(n["ident"].startswith("out:") for n in b_nodes)
    finals=sorted((e for e in b["out"] if e["value"].startswith("out:")),key=lambda e:e["cycle"])
    assert [e["row"] for e in finals]==list(range(start,stop))
    writes=[{**e,"cycle":e["cycle"]+(0 if direct else 6),"sample":e["cycle"]+(1 if direct else 7),"address":(1<<(10+output_bank))+output_offset+(e["row"]-start),
             "bank":output_bank,"port":write_port,"core":filtercore} for e in finals]
    machines=[m for m in [a,b] if m]
    for machine in machines:check_medm_machine(machine)
    compiled={m["core"]:compile_medm(m) for m in machines}
    return {"start":start,"stop":stop,"lane":lane,"read_core":readcore,"filter_core":filtercore,
            "front":front if a else None,"back":back,"cut":cut,"input_bank":input_bank,
            "output_bank":output_bank,"read_port":read_port,"write_port":write_port,
            "direct_output":direct,"data_di":2*back if direct else 2*filtercore+1,
            "reads":reads,"carry":carry,"writes":writes,"machines":machines,"medm_programs":compiled}

def make_scheme(rows,cols,full=False,*,input_bank=0,output_bank=4,
                input_offset=0,output_offset=0,read_port=0,write_port=8):
    tree=build_tree(rows,cols)
    lanes=[]
    bounds=[(0,rows)] if not full else [(0,rows//2),(rows//2,rows)]
    for i,(start,stop) in enumerate(bounds):
        if start==stop:continue
        options=[]
        for cut in ([0] if tree["levels"]==0 else range(1,min(2,tree["levels"])+1)):
            try:
                x=make_lane(tree,cols,start,stop,i,i if full else input_bank,8+i if full else output_bank,
                            i if full else read_port,8+i if full else write_port,cut,
                            0 if full else input_offset,0 if full else output_offset)
                options.append(x)
            except ValueError:pass
        if not options:raise ValueError(f"Medm无法部署rows={stop-start} K={cols}，GPR或指令容量未闭合")
        lanes.append(min(options,key=lambda x:(x["writes"][-1]["sample"],sum(len(p["code"]) for p in x["medm_programs"].values()))))
    end=max(e["sample"] for l in lanes for e in l["writes"])
    heavy={};tx={};rx={};routes={};medm={}
    def addtx(core,ch,items):
        tx[f"{core}:{ch}"]=[dict(e) for e in items]
    for l in lanes:
        h,f=l["read_core"],l["filter_core"];m0=l["front"];m1=l["back"];rp,wp=l["read_port"],l["write_port"]
        rd={e["cycle"]-3:e for e in l["reads"]};rt={e["cycle"]-2:e for e in l["reads"]};tail={e["cycle"]-2:e for e in l["carry"]}
        ft={e["cycle"]-2:e for e in l["writes"]};fa={e["cycle"]-3:e for e in l["writes"]}
        hwords={};fwords={}
        for c in range(8,end+5):
            hwords[c]={8:reg(1<<16,0),9:reg((1<<9)|(1<<10),1),10:reg(1<<11,(1<<(10+l["input_bank"]))+(0 if full else input_offset)-1)}.get(c,op(
                tx0=4 if c in rt else 0,tx1=7 if c in tail else 0,high=(3,1,3,3),
                g3=(4 if c in rd and rd[c]["column"]==0 and rd[c]["row"]>l["start"] and cols%2 else 3 if c in rd else 0,5,5),
                g4=(0,0,0),g0=(0,0,0),g1=(0,0,0),g2=(0,0,0)))
            fwords[c]={8:reg(1<<9,1),9:reg(1<<10,0),10:reg(1<<11,(1<<(10+l["output_bank"]))+(0 if full else output_offset)-1)}.get(c,op(
                tx0=4 if c in ft else 0,tx1=7 if c in ft and not l["direct_output"] else 0,high=(3,1,3,3),
                g3=(3 if c in fa else 2,5,5),g4=(0,0,0),g0=(0,0,0),g1=(0,0,0),g2=(0,0,0)))
        heavy[h]=compile_core(hwords,[{"config":10,"end":end}])
        heavy[f]=compile_core(fwords,[{"config":10,"end":end}])
        addtx(h,0,l["reads"]);addtx(h,1,l["carry"]);addtx(f,0,l["writes"]);addtx(f,1,[] if l["direct_output"] else l["writes"])
        if l["carry"]:
            routes[2*h]=21+rp
            rx[str(h)]={"0":[{**e,"cycle":e["cycle"]+2} for e in l["reads"]],"1":[]}
        for m in l["machines"]:
            medm[m["core"]]=l["medm_programs"][m["core"]]
            addtx(m["core"],0,m["out"])
            rx[str(m["core"]) ]={"0":[e for e in m["incoming"] if e["channel"]==0],
                                "1":[e for e in m["incoming"] if e["channel"]==1]}
        rx[str(f)]={"0":[] if l["direct_output"] else [{**e,"cycle":e["cycle"]+1} for e in l["machines"][-1]["out"]],"1":[]}
        routes[26+3*rp]=2*h+1
        routes[2*(m0 if m0 is not None else m1)]=21+rp
        if m0 is not None:routes[2*m1]=2*m0+1
        if l["carry"]:routes[2*m1+1]=2*h+2
        if not l["direct_output"]:routes[2*f]=2*m1+1
        routes[24+3*wp]=2*f+1;routes[25+3*wp]=l["data_di"]+1
    used=sum(1<<k for k in set(heavy)|set(medm))
    fp=[n for l in lanes for m in l["machines"] for n in m["jobs"]]
    assert len(fp)==rows*cols
    data={"profile":VARIANTS_PROFILE,"label":"Full / UPT2" if full else "Medm / UPT1","upt":2 if full else 1,
          "rows":rows,"cols":cols,"input_num":rows*cols,"input_stride":even_stride(cols),
          "used_mask":used,"heavy_cores":sorted(heavy),"medm_cores":sorted(medm),"active_lanes":len(lanes),
          "lanes":[{k:v for k,v in l.items() if k not in ["machines","medm_programs"]} for l in lanes],
          "jobs":fp,"gpr_writes":[{**e,"core":m["core"]} for l in lanes for m in l["machines"] for e in m["writes"]],
          "rx":rx,"tx":tx,"routes":{str(k):v for k,v in routes.items()},
          "final_sample":end,"instruction_count":sum(len(p["cp"])+len(p["dp"]) for p in heavy.values())+
             sum(len(p["code"]) for p in medm.values())+26,
          "program_counts":{str(k):{"cp":len(v["cp"]),"dp":len(v["dp"])} for k,v in heavy.items()}|
                           {str(k):{"medm":len(v["code"]),"loop":v["loop"]} for k,v in medm.items()}}
    return data,heavy,medm
