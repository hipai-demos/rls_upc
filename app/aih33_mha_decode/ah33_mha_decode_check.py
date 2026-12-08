"""整数MHA：正式汇编、独立C和软件模型检查。
Revision: r0p0 / 2026-10-20 / ym+gpt-6-astra：实现连续Wo及本例模型验收。
Revision: r0p1 / 2026-10-27 / ym+gpt-6-astra：新增单UPT六拍QKV及同次原始QK阶段模式；原完整模式保留。
Revision: r0p2 / 2026-11-05 / ym+gpt-6-astra：完整检查统一打印性能与最终y逐位统计，新增只读存档重放。
Revision: r0p3 / 2026-11-05 / ym+gpt-6-astra：完整Decode直接装配正式.v，独立参考使用同一.c中的两个整数入口。
Revision: r0p4 / 2026-11-06 / ym+gpt-6-astra：默认检查公共.vrl运行，保留原验收及未观测项；旧Icarus仅显式指定。
修订 2026-11-06 / ym+gpt-6-astra：公共regression按y/KV及写回协议判定，内部观测保留调试；公共性能以时钟0到末y写请求统计。
修订 2026-11-11 / ym+gpt-6-astra：开发阶段显式保存原始输入；正式装配只加载交付文件。
复用06_MHA_decode的Native流式体与当前接口QKV地址核；本目录不读hw/design。
"""
from __future__ import annotations
import prog_hex
import atexit
import argparse, ctypes, hashlib, json, os, random, re, shlex, shutil, subprocess, sys, tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
HERE=Path(__file__).resolve().parent
CASE_V="ah33_mha_decode.v"
CASE_C="ah33_mha_decode.c"
ROOT=HERE.parents[2]
MASK=0xffffffff
BT=chr(96)
MODEL=ROOT/"run/compiler-ai/aihot/ah31_mha_decode/model-upu7-load-45811735/upc_upu7_load.vvp"
MODEL_ORIGIN=MODEL
def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def write(p,s): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding="utf-8",newline="\n")
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def model_with_upu7_image(path):
    """用户授权的启动装载补齐；沿用模型已有初始化线程，不改运算和时序逻辑。"""
    digest=sha(path)
    directory=_scratch('model-upu7-load-'+digest[:8])
    target=directory/'upc_upu7_load.vvp';record=directory/'loader.json'
    if record.exists():
        binding=json.loads(record.read_text())
        assert binding['origin_sha256']==digest and sha(target)==binding['model_sha256'],'模型装载副本身份不匹配'
        return target
    source=path.read_text();scopes={};scope=None;memory=None
    for line in source.splitlines():
        m=re.match(r'(S_\w+) \.scope .*?, "([^"]+)".*',line)
        if m:
            parent=re.search(r', (S_\w+);$',line);scope=m[1]
            scopes[scope]=(m[2],parent[1] if parent else None)
        elif '.array "mem"' in line:
            names=[];q=scope
            while q in scopes:
                n,q=scopes[q];names.append(n)
            if '.'.join(names[::-1])=='tb_upc_top.DUT.upt0.u_upu7.u_cp_iram.u_sram':memory=line.split()[0]
    assert memory,'模型缺少UPU7指令RAM'
    if any('$readmemh' in line and memory in line for line in source.splitlines()):return path
    parameter=re.search(r'(P_\w+) \.param/str "UPT0_UPU7_CIRAM_INITF"[^\n]+',source)[1]
    previous=re.search(r'    %vpi_call/w (\d+ \d+) "\$readmemh", (P_\w+), (v\w+) \{0 0 0\};',source)
    assert previous
    instruction=f'    %vpi_call/w {previous[1]} "$readmemh", {parameter}, {memory} {{0 0 0}};'
    patched=source[:previous.end()]+'\n'+instruction+source[previous.end():]
    if target.exists():assert target.read_text()==patched,'已保存模型副本不匹配'
    else:
        write(target,patched)
        write(directory/'loader.json',json.dumps({'origin':str(path),'origin_sha256':sha(path),
              'model':str(target),'model_sha256':sha(target),'inserted_instruction':instruction,
              'scope':'UPU7 instruction RAM startup readmemh only'},indent=2)+'\n')
    return target
def execute(cmd,cwd,log):
    p=subprocess.run([str(x) for x in cmd],cwd=cwd,env=dict(os.environ,IVERILOG_DUMPER="none"),
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=600)
    log.write_bytes(("+ "+shlex.join([str(x) for x in cmd])+"\ncwd: "+str(cwd)+"\n").encode()+p.stdout)
    if p.returncode: raise RuntimeError(f"命令失败{p.returncode}: {log}")
class NP:
    def __init__(self,name): self.name=name;self.rows=[];self.labels={}
    def emit(self,name,*args): self.rows.append((name,list(args)))
    def reg(self,a,v,source=0): self.emit("upu_medm_reg",source,a,f"32'h{v&MASK:08x}")
    def op(self,a1=63,a0=63,w=(7,7,7,7,7,7),r=(7,1,3,7,1,0),st=0,b0=0,b1=0,target=0):
        self.emit("upu_medm_opr",0,st,b0,b1,target,a1,a0,*w,*r)
    def ins(self,alu0=63,alu1=63,wr0=7,wr2=7,wr3=7,wr5=7,rd0=7,rd1=7,rd2=7,rd3=7,rd4=7,rd5=7,halt=False,st=0,b0=0,b1=0,target=0):
        self.op(a0=alu0,a1=alu1,w=(wr5,7,wr3,wr2,7,wr0),r=(rd5,rd4,rd3,rd2,rd1,rd0),st=st,b0=1 if halt else b0,b1=b1,target=target)
    def boot(self): self.reg(3,0x4000);self.op(st=1,b0=1)
    def label(self,s): self.labels[s]=len(self.rows)
    def jump(self,s): self.op(b0=2,target="@"+s)
    def pad(self,n):
        assert len(self.rows)<=n,(self.name,len(self.rows),n)
        while len(self.rows)<n:self.ins()
    def text(self):
        lines=[]
        for pc,(name,aa) in enumerate(self.rows):
            aa=[self.labels[v[1:]] if isinstance(v,str) and v.startswith("@") else self.labels[v[1:]]-pc if isinstance(v,str) and v.startswith('~') else v for v in aa]
            if name=="upu_medm_opr" and (aa[2]==2 or aa[3]==2): assert 0<=int(aa[4])<512,(self.name,aa)
            lines.append(name+"("+",".join(map(str,aa))+");")
        return lines
def dop(tx0=0,tx1=0,g0=(0,5,5),g1=(0,5,5),g2=(0,5,5),g3=(2,5,5),g4=(0,0,0),hi=(3,3,3,3)):
    return "dpi_opr("+",".join(map(str,[tx1,tx0,0,0,0,0,*hi,*g4,*g3,*g2,*g1,*g0]))+");"
def cstep(i):return f"cpi_pcs(0,0,{BT}M01_PLS1,{BT}M00_PLS1,0,{i});"
def cjump(pc,i=0):return f"cpi_pcs(0,0,0,0,{pc},{i});"
class HP:
    def __init__(self):
        self.dp=[dop()];self.cp=[f"cpi_reg({BT}RADR_STAT1_MASK2,16'h0100,0);",
        f"cpi_pcs(0,{BT}M10_BT,{BT}M01_IDLT,{BT}M00_PLS0,0,0);",
        f"cpi_reg({BT}RADR_STAT1_MASK2,0,0);"];self.labels={}
    def data(self,s):
        if s not in self.dp:self.dp.append(s)
        return self.dp.index(s)
    def reg(self,r,v):self.cp.append(cstep(self.data(f"dpi_reg(32'h{1<<r:x},32'h{v&MASK:08x});")))
    def issue(self,s):self.cp.append(cstep(self.data(s)))
    def pad(self,n):
        assert len(self.cp)<=n,(len(self.cp),n)
        self.cp.extend([cstep(0)]*(n-len(self.cp)))
    def stop(self):
        self.labels["halt"]=len(self.cp);self.cp.append(cjump(len(self.cp),0));return self
    def wait(self,cycles):
        assert cycles>=12
        self.cp.extend([f"cpi_reg({BT}RADR_CNT0_MISCX,16'h0160,0);",
          f"cpi_reg({BT}RADR_STAT1_MASK1,1,0);",f"cpi_reg({BT}RADR_CNT0_START,0,0);",
          f"cpi_reg({BT}RADR_CNT0_ENDXX,{cycles-8},0);",f"cpi_reg({BT}RADR_CNT0_MISCX,16'h0161,0);"])
        self.cp.append(f"cpi_pcs(0,{BT}M10_BF,{BT}M01_ADDR,{BT}M00_PLS1,{len(self.cp)},0);")
def parked():
    return HP().stop()
def vector_reader(base, groups):
    p=HP();p.reg(1,0)
    p.pad(31)
    for register,value in [("STAT1_MASK1",1),("CNT0_START",0),("CNT0_ENDXX",groups*56-3)]:
        p.cp.append(f"cpi_reg({BT}RADR_{register},{value},0);")
    p.cp.append(f"cpi_reg({BT}RADR_CNT0_MISCX,16'h0161,0);")
    body=len(p.cp)
    for k in range(8):
        p.reg(0,base+k);p.issue(dop(g0=(0,5,5)));p.issue(dop(g0=(0,5,5)))
        p.issue(dop(tx0=1,g0=(0,5,5)))
        for _ in range(2):p.issue(dop(g0=(0,5,5)))
        p.cp.append(f"cpi_pcs(0,{BT}M10_BF,{BT}M01_ADDR,{BT}M00_PLS1,{body},0);" if k==7 else cstep(0))
    return p.stop()
def route_words(routes):
    value=0
    def di(s):
        m=re.fullmatch(r"upu(\d).tx([01])",s)
        return 2*int(m[1])+int(m[2]) if m else (16+int(s[-1]) if s.startswith("tpu") else 20+int(re.search(r"p(\d+)",s)[1]))
    def do(s):
        m=re.fullmatch(r"upu(\d).rx([01])",s)
        if m:return 2*int(m[1])+int(m[2])
        if s.startswith("tpu.i"):return (16 if s[5]=="a" else 20)+int(s[-1])
        m=re.fullmatch(r"udm.p(\d+).(mwa|mwd|mra)",s)
        return 24+3*int(m[1])+["mwa","mwd","mra"].index(m[2])
    for s,d in routes:
        shift=6*do(d);assert not ((value>>shift)&63),d
        value|=(di(s)+1)<<shift
    return [(value>>(32*i))&MASK for i in range(14)]
def native_wait(p,cycles):
    assert cycles>=8
    p.reg(2,0x160);p.reg(0,(cycles-8)<<16);p.reg(3,1);p.reg(2,0x161);p.op(st=1,b0=1);p.reg(2,0x160)
def control(end):
    p=NP("uctl")
    for a,v in [(0x19,0x800),(0x16,0x00200802),(0x17,2),(0x19,0x800),(0x19,0xc00),(0x19,0x800)]:p.reg(a,v)
    for _ in range(43):p.ins()
    p.reg(0x15,0x00115555)
    for _ in range(4):p.ins()
    p.reg(0x15,0)
    native_wait(p,end)
    p.emit("upu_medm_reg",15,15,0);p.ins()
    return p
def done_program(at):
    p=HP()
    for r,v in [(11,(1<<25)+519),(9,0),(10,0),(0,1),(1,0)]:p.reg(r,v)
    if at-len(p.cp)>=12:p.wait(at-len(p.cp))
    else:p.pad(at)
    warm=dop(g0=(0,5,5),g3=(3,5,5))
    for _ in range(4):p.issue(warm)
    p.issue(dop(tx0=4,tx1=1,g0=(0,5,5),g3=(3,5,5)));p.issue(dop())
    return p.stop()

CURRENT_W_CP=["cpi_reg(`RADR_STAT1_MASK2,16'h0100,0);","cpi_pcs(`PCS_NOX,`M10_BT,`M01_IDLT,`M00_PLS0,0,0);","cpi_reg(`RADR_STAT1_MASK2,0,1);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,2);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,3);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_reg(`RADR_STAT1_MASK1,1,0);","cpi_reg(`RADR_CNT0_START,0,0);","cpi_reg(`RADR_CNT0_ENDXX,1334,0);","cpi_reg(`RADR_CNT0_MISCX,(A0_CntMisc_cfg0_loop[15:0] | 16'd0),0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,4);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BA,`M01_PLS1,`M00_PLS1,0,0);","cpi_pcs(`PCS_NOX,`M10_BF,`M01_ADDR,`M00_PLS1,33,0);"]
CURRENT_W_DP=["dpi_opr(0,0,0,0,0,0,0,0,0,0,0,5,5,2,5,5,0,5,5,0,5,5,0,5,5);","dpi_reg(32'h800,32'h0c03bfff);","dpi_reg(32'h200,32'h00000001);","dpi_reg(32'h400,32'h00000000);","dpi_opr(0,4,0,0,0,0,0,0,0,0,0,5,5,3,5,5,0,5,5,0,5,5,0,5,5);"]

def tensor_projection(groups):
    p=NP('ct_tpu_prog');p.boot()
    while len(p.rows)<23:p.reg(16,0xbfb0)
    for r in [0,0,1,2,3]:p.reg(16,0xbfb0+r)
    while len(p.rows)<32:p.reg(16,0xbfb3)
    p.reg(0,(groups*56-2)<<16);p.reg(3,1);p.reg(2,0x01600161)
    p.emit('upu_medm_opr',1,0,0,0,0,63,63,*([7]*12))
    assert len(p.rows)==36
    p.label('body')
    for pair,(compute,load) in enumerate([(0xff9f,0xffbc),(0xbf93,0xbfb0)]):
        # The preceding A is still reading B during the leading load beat.
        # Change the load slot now, but retain its read selector for one cycle.
        p.reg(16,load^0x4000)
        for r in [0,1,2,3]:p.reg(16,load+r)
        p.reg(16,compute)
        if pair==0:p.ins()
        else:p.op(st=1,b0=3)
    p.reg(16,0xbf80)
    for _ in range(8):p.ins()
    p.label('halt');p.ins(halt=True)
    return p

def native_projection(groups, lane, wo=False, compact=False, preseed=False, tracked=False):
    p=NP(f'qkv_out{lane+4}_prog');p.boot()
    pub_lane = 2 if wo else lane
    if not preseed:
        for address,value in [(5,0),(6,0),(9,4),(10,(1 << (18+lane)) if wo else lane)]:p.reg(address,value)
    p.reg(13,0x65)
    # GPR1/3 start invalid: there is no retired result/address in the first group.
    p.ins(wr2=0,wr5=5);p.ins();p.ins(wr2=4);p.ins()
    p.reg(13,0xa5);p.ins(wr5=6);p.ins();p.reg(13,0x9e)
    if wo:
        p.ins(alu0=9,alu1=9,wr0=1,wr3=3,rd0=7,rd1=7,rd3=7,rd4=7);p.ins()
    if not compact:p.pad(38)
    p.reg(0,(39 if compact else 45)<<16);p.reg(1,(groups*56-2 if compact else groups*56+4)<<16);p.reg(3,1);p.reg(2,0x01610161)
    if not compact:p.pad(48)
    p.emit('upu_medm_opr',1,0,0,0,0,63,63,*([7]*12))
    p.label('prologue')
    # Publish the old group and fetch the new base while DI0 pop is paused.
    # Its real FIFO holds the next partial pair; offsets12/14 catch up to II7.
    for offset in range(21):
        if offset in (0,12):p.ins(wr2=2)
        elif offset==14:p.ins(alu0=0,wr0=0,wr2=2,rd0=0,rd1=2)  # read old GPR2, capture next GPR2
        elif offset in (2,16):p.ins(alu0=0,wr0=0,rd0=0,rd1=2)
        elif offset==4:p.reg(13,0xfef5)
        elif 5<=offset<=8:
            if offset==5+pub_lane:p.ins(alu0=9 if tracked else 0,alu1=9 if tracked else 0,rd0=1,rd1=1 if tracked else 4,rd3=3,rd4=3 if tracked else 4,wr5=5 if offset==6 else 7)
            else:p.ins(wr5=5 if offset==6 else 7)
        elif offset==10:p.reg(13,0x9e)
        elif offset==18:p.reg(3,1)
        else:p.ins()
    p.label('body')
    p.ins(wr2=2);p.ins();p.ins(alu0=0,wr0=0,rd0=0,rd1=2);p.ins()
    p.ins(alu1=0,wr3=3,rd3=5,rd4=6)
    p.op(st=1,b1=2,target='@last_pair');p.jump('body')
    p.label('last_pair');p.ins()
    for offset in range(14):
        if offset in (0,7):p.ins(wr2=2)
        elif offset in (2,9):p.ins(alu0=0,wr0=0,rd0=0,rd1=2)
        elif offset==4:p.reg(3,2)
        elif offset==5:p.reg(0,45<<16)
        elif offset==6:p.reg(2,0x01600161)
        elif offset==11:
            p.label('retire')
            if tracked:p.ins(alu0=2,wr0=5,rd0=0,rd1=0,alu1=9,wr3=1,rd3=0,rd4=0)
            else:p.ins(alu1=0,wr3=1,rd3=0,rd4=4)
        elif offset==12:
            p.label('clear');p.ins(alu0=1,wr0=0,rd0=4,rd1=4)
        elif offset==13:
            if tracked:p.op(st=1,b0=3,a0=0,w=(7,7,7,7,7,4),r=(7,7,7,7,5,4))
            else:p.op(st=1,b0=3)
        else:p.ins()
    p.label('publish')
    if tracked:p.ins()
    p.reg(13,0xfe65)
    for _ in range(1 if compact and wo else pub_lane):p.ins()
    p.ins(alu0=9 if tracked else 0,alu1=9 if tracked else 0,rd0=1,rd1=1 if tracked else 4,rd3=3,rd4=3 if tracked else 4)
    for _ in range(8):p.ins()
    p.reg(13,0x65)
    p.label('halt');p.ins(halt=True)
    return p


def vector_reader6(base, groups):
    """六槽A请求；只用于本轮单UPT阶段模式。"""
    p=HP();p.reg(1,0);p.pad(31)
    for register,value in [("STAT1_MASK1",1),("CNT0_START",0),("CNT0_ENDXX",groups*48-3)]:
        p.cp.append(f"cpi_reg({BT}RADR_{register},{value},0);")
    p.cp.append(f"cpi_reg({BT}RADR_CNT0_MISCX,16'h0161,0);")
    body=len(p.cp)
    for k in range(8):
        p.reg(0,base+k)
        p.issue(dop(g0=(0,5,5)));p.issue(dop(g0=(0,5,5)))
        p.issue(dop(tx0=1,g0=(0,5,5)));p.issue(dop(g0=(0,5,5)))
        if k==7:p.cp.append(f"cpi_pcs(0,{BT}M10_BF,{BT}M01_ADDR,{BT}M00_PLS1,{body},0);")
        else:p.issue(dop(g0=(0,5,5)))
    return p.stop()


def weight_reader6(groups):
    p=HP();p.cp=CURRENT_W_CP[:33];p.dp=CURRENT_W_DP.copy()
    p.cp[31]=f"cpi_reg({BT}RADR_CNT0_ENDXX,{groups*48-9},0);"
    p.cp.extend([cstep(4)]*4+[cstep(0)])
    p.cp.append(f"cpi_pcs(0,{BT}M10_BF,{BT}M01_ADDR,{BT}M00_PLS1,33,0);")
    return p.stop()


def tensor_projection6(groups):
    """首load保留旧读选择；两槽计算窗口保留，回跳合在保持槽。"""
    p=tensor_projection(groups);p.rows=p.rows[:35]
    p.rows[32]=('upu_medm_reg',[0,0,f"32'h{(groups*48-1)<<16:08x}"])
    p.ins();p.emit('upu_medm_opr',1,0,0,0,0,63,63,*([7]*12))
    p.labels={'body':37}
    for pair,(compute,load) in enumerate([(0xff9f,0xffbc),(0xbf93,0xbfb0)]):
        p.reg(16,load^0x4000)
        for r in (1,2,3):p.reg(16,load+r)
        p.reg(16,compute)
        if pair==0:p.ins()
        else:p.op(st=1,b0=3)
    p.reg(16,0xbf80)
    for _ in range(8):p.ins()
    p.label('halt');p.ins(halt=True)
    return p


def native_projection6(groups, lane):
    """每48槽归约八个partial；全部双token仍按顺序真实消费。"""
    old=native_projection(groups,lane)
    p=NP(f'qkv6_out{lane+4}');p.rows=old.rows[:49];p.labels={'body':49}
    p.rows[39]=('upu_medm_reg',[0,1,f"32'h{(groups*48+4)<<16:08x}"])
    p.rows[40]=('upu_medm_reg',[0,3,"32'h00000002"])
    for offset in range(48):
        if offset in (0,12,18,24,30,36,42):p.ins(wr2=2)
        elif offset==14:p.ins(alu0=0,wr0=0,wr2=2,rd0=0,rd1=2)
        elif offset in (2,16,20,26,32,38,44):p.ins(alu0=0,wr0=0,rd0=0,rd1=2)
        elif offset==4:p.reg(13,0xfef5)
        elif 5<=offset<=8:
            if offset==5+lane:p.ins(alu0=0,alu1=0,rd0=1,rd1=4,rd3=3,rd4=4,wr5=5 if offset==6 else 7)
            else:p.ins(wr5=5 if offset==6 else 7)
        elif offset==10:p.reg(13,0x9e)
        elif offset in (22,28,34):p.ins(alu1=0,wr3=3,rd3=5,rd4=6)
        elif offset==46:p.ins(alu1=0,wr3=1,rd3=0,rd4=4)
        elif offset==47:p.op(st=1,b0=3,a0=1,w=(7,7,7,7,7,0),r=(7,7,7,7,4,4))
        else:p.ins()
    p.label('publish');p.rows.extend(old.rows[old.labels['publish']:])
    return p


OBSERVER_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vpi_user.h>
#define TOP "tb_upc_top.DUT.upt0."
static FILE *trace;
static int cycle=-1, failed=0;
static vpiHandle clk,rst,mem[16],cs[16],rwn[16],ra[16],wa[16],wd[16];
static vpiHandle pc[11],queues[33],dv[74],dd[74],dr[74],regs[4][14];
static vpiHandle cnt[3],carry[3];
static vpiHandle tev[8],ng[4][16],ni[4][18],gg[18];
static unsigned committed[40];
static vpiHandle gm,gd,bm,bd,em,ed,ctl,in0,in1,in2,mulout,divout,dsigned;
static vpiHandle handle(const char *name) {
    vpiHandle h=vpi_handle_by_name((PLI_BYTE8 *)name,0);
    if(!h){vpi_printf("MHA_OBSERVER_MISSING %s\n",name);exit(2);}
    return h;
}
static unsigned value(vpiHandle h) {
    s_vpi_value v={0};v.format=vpiVectorVal;vpi_get_value(h,&v);
    if(v.value.vector[0].bval)failed=1;
    return (unsigned)v.value.vector[0].aval;
}
static void word(FILE *f,vpiHandle h) {
    s_vpi_value v={0};v.format=vpiHexStrVal;vpi_get_value(h,&v);
    fprintf(f," %s",v.value.str);
}
static void dump(const char *name) {
    FILE *f=fopen(name,"w");if(!f){failed=1;return;}
    for(int b=0;b<16;b++)for(int a=0;a<1024;a++) {
        fprintf(f,"%d %d",b,a);word(f,vpi_handle_by_index(mem[b],a));fputc('\n',f);
    }
    fclose(f);
}
static PLI_INT32 settled(p_cb_data unused) {
    (void)unused;
    for(int i=0;i<40;i++){
        int b=i<32?8+i%4:15,a=i<32?48+i/4:512+i-32;
        unsigned now=value(vpi_handle_by_index(mem[b],a));
        if(cycle>0&&now!=committed[i])fprintf(trace,"M %d %d %x %08x\n",cycle,b,a,now);
        committed[i]=now;
    }
    if(cycle==1)for(int u=4;u<=7;u+=3){
        char path[256];snprintf(path,sizeof(path),TOP "u_upu%d.u_cp_iram.u_sram",u);
        vpiHandle scope=vpi_handle_by_name(path,0),it=scope?vpi_iterate(vpiMemory,scope):0,m;
        while(it&&(m=vpi_scan(it))){fprintf(trace,"ROM %d %d %s",cycle,u,vpi_get_str(vpiFullName,m));
          for(int a=0;a<2;a++)word(trace,vpi_handle_by_index(m,a));fputc('\n',trace);}
    }
    fprintf(trace,"P %d",cycle);
    for(int i=0;i<11;i++)word(trace,pc[i]);fputc('\n',trace);
    fprintf(trace,"F %d",cycle);
    for(int i=0;i<33;i++)word(trace,queues[i]);fputc('\n',trace);
    for(int u=0;u<4;u++) {
        fprintf(trace,"H %d %d",cycle,u);
        for(int i=0;i<14;i++)word(trace,regs[u][i]);fputc('\n',trace);
    }
    for(int u=0;u<3;u++) {fprintf(trace,"C %d %d",cycle,u);word(trace,cnt[u]);word(trace,carry[u]);fputc('\n',trace);}
    fprintf(trace,"B %d",cycle);word(trace,bm);word(trace,bd);fputc('\n',trace);
    for(int u=0;u<4;u++){fprintf(trace,"N %d %d",cycle,u+4);for(int i=0;i<16;i++)word(trace,ng[u][i]);fputc('\n',trace);}
    return 0;
}
static PLI_INT32 tick(p_cb_data unused) {
    (void)unused;
    if(!value(clk)||!value(rst))return 0;
    cycle++;
    for(int p=0;p<74;p++)if(value(dv[p])) {
        fprintf(trace,"D %d %d",cycle,p);word(trace,dd[p]);word(trace,dr[p]);fputc('\n',trace);
    }
    fprintf(trace,"T %d",cycle);for(int i=0;i<8;i++)word(trace,tev[i]);fputc('\n',trace);
    for(int u=0;u<4;u++){fprintf(trace,"NI %d %d",cycle,u+4);for(int i=0;i<18;i++)word(trace,ni[u][i]);fputc('\n',trace);}
    fprintf(trace,"G %d",cycle);for(int i=0;i<18;i++)word(trace,gg[i]);fputc('\n',trace);
    if(value(gm)&&!value(bm)) {fprintf(trace,"GM %d",cycle);word(trace,ctl);word(trace,in0);word(trace,in1);word(trace,in2);fputc('\n',trace);}
    if(value(gd)&&!value(bd)) {fprintf(trace,"GD %d",cycle);word(trace,ctl);word(trace,in0);word(trace,in1);word(trace,dsigned);fputc('\n',trace);}
    if(value(em)) {fprintf(trace,"FM %d",cycle);word(trace,mulout);fputc('\n',trace);}
    if(value(ed)) {fprintf(trace,"FD %d",cycle);word(trace,divout);fputc('\n',trace);}
    for(int b=0;b<16;b++)if(value(cs[b])) {
        if(value(rwn[b])) {
            fprintf(trace,"R %d %d",cycle,b);word(trace,ra[b]);fputc('\n',trace);
        } else {
            fprintf(trace,"W %d %d",cycle,b);word(trace,wa[b]);word(trace,wd[b]);fputc('\n',trace);
        }
    }
    s_cb_data cb={0};s_vpi_time time={0};time.type=vpiSimTime;
    cb.reason=cbReadOnlySynch;cb.cb_rtn=settled;cb.time=&time;vpi_register_cb(&cb);
    return 0;
}
static PLI_INT32 start(p_cb_data unused) {
    (void)unused;char path[256];
    trace=fopen("run/out/mha_trace.txt","w");if(!trace)exit(2);
    clk=handle("tb_upc_top.DUT.clk");rst=handle("tb_upc_top.DUT.rst_n");
    const char *fields[]={"mem","mem_cs","mem_rwn","mem_raddr","mem_waddr","mem_wdata"};
    for(int b=0;b<16;b++) {
        vpiHandle *dest[]={&mem[b],&cs[b],&rwn[b],&ra[b],&wa[b],&wd[b]};
        for(int i=0;i<6;i++){snprintf(path,sizeof(path),TOP "u_udm.BANK_ARB[%d].u_mb.%s",b,fields[i]);*dest[i]=handle(path);}
    }
    for(int u=0;u<8;u++){snprintf(path,sizeof(path),TOP "u_upu%d.%s",u,u<4?"cp_pc":"pc");pc[u]=handle(path);}
    pc[8]=handle(TOP "u_tpu.u_cp.pc");pc[9]=handle(TOP "u_dsw.u_cp.pc");pc[10]=handle(TOP "u_uctl.u_cp.pc");
    const char *heavy[]={"rx0","rx1","tx0","tx1"};
    const char *medm[]={"di0","di1","do0","do1"};
    for(int u=0;u<8;u++)for(int q=0;q<4;q++) {
        snprintf(path,sizeof(path),TOP "u_upu%d.%su_%s_fifo.fifo_cnt",u,u<4?"u_hevy_dp.":"",u<4?heavy[q]:medm[q]);
        queues[4*u+q]=handle(path);
    }
    queues[32]=handle(TOP "u_tpu.u_dp.fifo_cnt");
    for(int p=0;p<74;p++) {
        snprintf(path,sizeof(path),TOP "u_dsw.do%d_vld",p);dv[p]=handle(path);
        snprintf(path,sizeof(path),TOP "u_dsw.do%d_data",p);dd[p]=handle(path);
        snprintf(path,sizeof(path),TOP "u_dsw.do%d_rdy",p);dr[p]=handle(path);
    }
    /* 迁移时交换r29/r31：旧r31的发布状态放到当前可直接TX的r29。 */
    const char *names[]={"r12","r12_vld","r13","r13_vld","r14","r14_vld","r31","r31_vld","r0","r1","r2","r8","r11","dp_pc"};
    for(int u=0;u<4;u++)for(int i=0;i<14;i++) {
        snprintf(path,sizeof(path),TOP "u_upu%d.u_hevy_dp.%s",u,names[i]);regs[u][i]=handle(path);
    }
    for(int u=0;u<3;u++) {
        snprintf(path,sizeof(path),TOP "u_upu%d.u_hevy_cp.cp_cnt0.cnt",u);cnt[u]=handle(path);
        snprintf(path,sizeof(path),TOP "u_upu%d.u_hevy_cp.cp_cnt0.co",u);carry[u]=handle(path);
    }
    const char *tfields[]={"a_fire","b_fire","mult_in_vld","prod_push_vld","iB_bsel_do","iB_bsel_ld","iB_addr","fifo_cnt"};
    for(int i=0;i<8;i++){snprintf(path,sizeof(path),TOP "u_tpu.u_dp.%s",tfields[i]);tev[i]=handle(path);}
    const char *ifields[]={"pc","i_wr0_sel","i_wr2_sel","i_wr3_sel","i_wr5_sel","u_alu0.alu_ctl","u_alu1.alu_ctl",
      "sfr_2gpr_0","sfr_2gpr_0_vld","sfr_pop_di0_gpr","sfr_out_sel","alu0_out0","alu0_out0_vld","cnt0_out","cnt1_out","regf_rd0","regf_rd1","sfr_pop_di1_gpr"};
    for(int u=0;u<4;u++){
      for(int i=0;i<8;i++){snprintf(path,sizeof(path),TOP "u_upu%d.u_regf.regf[%d]",u+4,i);ng[u][i]=handle(path);snprintf(path,sizeof(path),TOP "u_upu%d.u_regf.regf_vld[%d]",u+4,i);ng[u][i+8]=handle(path);}
      for(int i=0;i<18;i++){snprintf(path,sizeof(path),TOP "u_upu%d.%s",u+4,ifields[i]);ni[u][i]=handle(path);}
    }
    const char *gfields[]={"r28","r28_vld","r29","r29_vld","r9","r9_vld","r10","r10_vld","r11","r11_vld","grp3_out0_r","grp3_out0_vld","r30","r30_vld","r8","r8_vld","instr_grp3_func","grp3_in2_vld"};
    for(int i=0;i<18;i++){snprintf(path,sizeof(path),TOP "u_upu0.u_hevy_dp.%s",gfields[i]);gg[i]=handle(path);}
    gm=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_start_mul");
    gd=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_start_div");
    bm=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_mul_busy");
    bd=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_div_busy");
    em=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_mul_done");
    ed=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_div_done");
    ctl=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_ctl");
    in0=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_in0");
    in1=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_in1");
    in2=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_in2");
    mulout=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_mul_product");
    divout=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_div_quotient");
    dsigned=handle(TOP "u_upu0.u_hevy_dp.u_alu_hevy.grp4_div_signed_w");
    s_cb_data cb={0};cb.obj=clk;cb.reason=cbValueChange;cb.cb_rtn=tick;vpi_register_cb(&cb);
    return 0;
}
static PLI_INT32 finish(p_cb_data unused) {
    (void)unused;dump("run/out/mha_final_memory.txt");
    fprintf(trace,"END %d %d\n",cycle,failed);fclose(trace);
    vpi_printf("MHA_OBSERVER_END cycle=%d failed=%d\n",cycle,failed);return 0;
}
static void setup(void) {
    s_cb_data cb={0};cb.reason=cbStartOfSimulation;cb.cb_rtn=start;vpi_register_cb(&cb);
    cb.reason=cbEndOfSimulation;cb.cb_rtn=finish;vpi_register_cb(&cb);
}
void (*vlog_startup_routines[])(void)={setup,0};
'''

def np_park():
    p=NP("park");p.boot();p.label("halt");p.ins(halt=True);return p

def stream_q_addresses():
    p=HP();common=dict(hi=(5,4,3,3),g0=(2,5,5),g1=(0,4,5),g3=(0,5,4))
    p.dp[0]=dop(**common)
    for h in range(2):
        p.pad(3+198*h)
        for r,v in [(0,0),(1,0),(3,0),(4,15),(9,(1<<24)+16*h),(10,0)]:p.reg(r,v)
        for _ in range(3):p.issue(dop(**dict(common,g0=(0,5,5))))
        p.pad(17+198*h);p.reg(0,1)
        p.pad(56+198*h)
        for _ in range(128):p.issue(dop(tx0=4,**common))
    return p.stop()

def stream_k_addresses():
    p=HP()
    for r,v in [(9,1),(10,0)]:p.reg(r,v)
    for h in range(2):
        p.pad(52+198*h);p.reg(11,(1<<22)+512*h-1)
        p.issue(dop(g3=(3,5,5)));p.issue(dop());p.pad(56+198*h)
        for _ in range(128):p.issue(dop(tx0=4,g3=(3,5,5)))
    return p.stop()

def stream_scores(raw=False):
    """连续unsigned前缀；相邻16项前缀相减得到原式dot，不改C的模32位语义。"""
    p=HP();p.reg(7,2);events={}
    def op(t,**kw):
        row=events.setdefault(t,{})
        if 'hi' in kw and 'hi' in row:
            kw['hi']=tuple(b if b!=3 else a for a,b in zip(row['hi'],kw['hi']))
        row.update(kw)
    loads={}
    for h in range(2):
        b=64+198*h
        for k,(r,v) in enumerate([(11,0),(9,0),(10,0),(1,0)]):loads[b-8+k]=(r,v)
        for t in range(b-4,b):op(t,g3=(3,5,5))
        for i in range(128):op(b+i,hi=(3,3,1,1),g3=(3 if i<3 else 2,5 if i<2 else 3,5 if i<2 else 3))
        for i in range(3):op(b+128+i,g3=(2,3,3))
        for n in range(8):
            c=b+19+16*n
            op(c,hi=(3,7,3,3));op(c+1,g0=(1,4,5))
            op(c+3,hi=(3,4,3,3))
            if raw:
                op(c+4,g0=(1,5,1));op(c+7,tx0=7)
            else:
                op(c+4,g0=(1,5,1),g2=(1,4,5))
                op(c+5,g2=(1,5,5));op(c+6,g2=(1,5,5));op(c+7,tx0=3,g2=(1,5,5))
    p.pad(5)
    for t in range(5,416):
        if t in loads:p.reg(*loads[t]);continue
        base=dict(g0=(1,5,5),g3=(3,0,0))
        # All streamed products must remain active while scale/publication runs.
        for h in range(2):
            b=64+198*h
            if b+3<=t<=b+130:base['g3']=(2,3,3)
            if b<=t<b+130:base['hi']=(3,3,1,1)
        ev=events.get(t,{})
        if 'hi' in ev and 'hi' in base:ev=dict(ev,hi=tuple(b if b!=3 else a for a,b in zip(base['hi'],ev['hi'])))
        base.update(ev);p.issue(dop(**base))
    return p.stop()

def stream_max_writer():
    p=HP();p.dp[0]=dop(g0=(1,5,5));skipped=0
    for h in range(2):
        shift=198*h
        init=12 if h==0 else 244
        p.pad(init+skipped)
        for r,v in [(1,0),(9,1),(10,0),(11,(1<<25)+8*h-1)]:p.reg(r,v)
        p.issue(dop(g3=(3,5,5)))
        for n in range(8):
            c=98+shift+16*n
            p.pad(c-4+skipped)
            for _ in range(2):p.issue(dop(hi=(3,3,3,1),g0=(1,5,5)))
            p.pad(c+skipped);p.issue(dop(tx0=4,tx1=5,g0=(1,3,5),g3=(3,5,5)))
            for _ in range(2):p.issue(dop(g0=(1,5,5)))
            p.cp.append(f"cpi_reg({BT}RADR_STAT1_MASK1,32,{p.data(dop(g0=(1,5,5)))});")
            branch=len(p.cp);join=branch+5
            p.cp.append(f"cpi_pcs(0,{BT}M10_BT,{BT}M01_ADDR,{BT}M00_PLS1,{branch+3},0);")
            p.issue(dop(g0=(1,5,1)));p.cp.append(cjump(join))
            p.issue(dop());p.cp.append(cjump(join));skipped+=2
        c=230+shift
        p.pad(c-7+skipped)
        for r,v in [(11,(1<<25)+256+h),(9,0),(0,0)]:p.reg(r,v)
        for _ in range(4):p.issue(dop(g0=(0,5,5),g3=(3,5,5)))
        p.issue(dop(tx0=4,tx1=1,g0=(0,5,5),g3=(3,5,5)))
    return p.stop()

def projection_descriptors(groups):
    p=HP()
    p.reg(9,4);p.reg(10,0)
    elapsed=len(p.cp)
    for g in range(groups):
        if g%4==0:
            if groups==8:base=48+g
            elif g<8:base=(1<<24)+4*g
            else:
                k=g%8;base=(1<<(22+(g//8-1)))+112+512*(k//4)+4*(k%4)
            p.reg(11,base-4);p.issue(dop(g3=(3,5,5)));p.issue(dop());elapsed+=3
        target=30+56*g
        gap=target-elapsed
        if gap>=12:p.wait(gap)
        else:p.cp.extend([cstep(0)]*gap)
        elapsed=target
        p.issue(dop(tx0=4,g3=(3,5,5)));elapsed+=1
    return p.stop()

class NativeCalendar:
    def __init__(self,name):self.name=name;self.events={}
    def ins(self,t,**kw):
        typ,row=self.events.setdefault(t,('ins',{}));assert typ=='ins',(self.name,t,typ)
        for k,v in kw.items():assert k not in row or row[k]==v,(self.name,t,k,row.get(k),v)
        row.update(kw)
    def reg(self,t,a,v,source=0):
        assert t not in self.events,(self.name,t,self.events.get(t));self.events[t]=('reg',(a,v,source))
    def pair(self,t,a,ga,b,gb,mem0=5,mem1=6,osel=0xfe00):
        self.reg(t,mem0,a);self.reg(t+1,mem1,b)
        self.reg(t+2,13,osel+(mem1<<4)+mem0)
        self.ins(t+3,wr2=ga,wr5=gb)
    def program(self,end):
        p=NP(self.name);p.boot()
        for t in range(2,end):
            typ,row=self.events.get(t,('ins',{}))
            if typ=='reg':p.reg(*row)
            else:p.ins(**row)
        p.ins(halt=True);return p

def postprocess_programs(first=80,prepare_wo=False):
    rr=NativeCalendar('post_reader');calc=NativeCalendar('post_math');ww=NativeCalendar('post_writer');sel=NativeCalendar('post_selector')
    rr.pair(4,0,0,1,1);rr.reg(9,13,0xfef5)
    calc.pair(4,0,4,1,6);calc.reg(9,5,0);calc.reg(10,13,0xfe5e)
    ww.pair(4,1,5,0,6);ww.reg(9,13,0xfe6e)
    for h in range(2):
        d=first+198*h
        # Reader: final max is read from its committed public object before scores.
        rr.reg(d-15,5,(1<<25)+256+h-1);rr.reg(d-14,13,0xfef5);rr.ins(d-13,wr2=0)
        rr.ins(d-11,alu0=0,wr0=0,rd0=0,rd1=1)
        rr.reg(d-8,5,(1<<25)+8*h-1);rr.ins(d-6,wr2=0)
        for n in range(8):rr.ins(d-3+4*n,alu0=0,wr0=0,rd0=0,rd1=1)
        for b in range(4):rr.reg(d+28+b,5+b,(1<<(10+b))+64+2*h-1)
        rr.reg(d+32,13,0xfe65);rr.ins(d+33,wr2=2,wr5=3)
        rr.reg(d+35,13,0xfe87);rr.ins(d+36,wr2=4,wr5=5);rr.reg(d+38,13,0xfef5)
        for n in range(8):
            t=d+39 if n==0 else d+41+4*n
            r=2+n%4;rr.ins(t,alu0=0,wr0=r,rd0=r,rd1=1)
        # code作CNT0的start、end=0，递减后的首carry只对应code=0。
        # 分支和行地址算术共槽；REG继承的SUB/AND均写幂等临时值。
        for k,v in enumerate([7,4,(1<<23)+512*h-1,0]):rr.reg(d+74+k,5+k,v)
        rr.reg(d+78,13,0xfe65);rr.ins(d+79,wr2=2,wr5=3)
        rr.reg(d+81,13,0xfe87);rr.ins(d+82,wr2=4,wr5=5);rr.reg(d+84,13,0xfef5)
        rr.ins(d+97,wr5=0)
        rr.reg(d+87,2,0x01e0)
        rr.ins(d+99,alu1=9,rd3=0,rd4=0,rd2=0);rr.ins(d+100,rd2=0)
        rr.reg(d+101,0,0,5);rr.reg(d+102,13,0xeef5)
        rr.ins(d+103,alu1=1,wr3=6,rd3=0,rd4=1);rr.reg(d+104,2,0x01e1)
        rr.ins(d+105,alu1=8,wr3=0,rd3=6,rd4=2);rr.reg(d+106,3,1)
        rr.ins(d+107,alu1=16,wr3=0,rd3=0,rd4=3,st=1,b1=2,target='@zero'+str(h))
        rr.ins(d+109,alu1=0,wr3=0,rd3=0,rd4=4);rr.reg(d+111,13,0xfef5)
        for i in range(16):rr.ins(d+112+4*i,alu0=0,wr0=0,rd0=0,rd1=1)
        # Math: m + score -> signed work and the original sum prefix.
        calc.reg(d-7,13,0xfe5e);calc.ins(d-5,wr2=1,wr5=3)
        for n in range(8):
            calc.ins(d+3+4*n,wr2=0)
            calc.ins(d+5+4*n,alu0=1,wr0=2,rd0=0,rd1=1)
            calc.ins(d+7+4*n,alu0=0,wr0=3,rd0=3,rd1=2)
        calc.reg(d+42,13,0xee5e)
        for n in range(8):
            calc.ins(d+45 if n==0 else d+47+4*n,wr2=0)
            calc.ins(d+49+4*n,alu0=2,rd0=0,rd1=3)
        calc.reg(d+98,13,0xeefe);calc.reg(d+100,2,0x01e0);calc.reg(d+102,3,1);calc.ins(d+104,wr5=1)
        calc.ins(d+105,rd2=1);calc.reg(d+106,0,0,5)
        calc.ins(d+107,alu1=3,wr3=5,rd3=1,rd4=4);calc.reg(d+108,2,0x01e1)
        calc.ins(d+109,alu1=1,wr3=5,rd3=4,rd4=5)
        calc.ins(d+111,st=1,b1=2,target='@zero'+str(h));calc.reg(d+112,13,0xfe5e)
        for i in range(16):
            calc.ins(d+118+4*i,wr2=0)
            calc.ins(d+120+4*i,alu0=8,rd0=0,rd1=5)
        calc.ins(d+180,alu1=9,rd3=6,rd4=6)
        # Writer: delta/sum tokens share RX0, but only final sums are public stores.
        for b in range(4):ww.reg(d+(-28 if h==0 else -100)+b,7+b,(1<<(10+b))+16+2*h-1)
        ww.reg(d+(-23 if h==0 else -95),6,(1<<25)+260+h)
        init=d+(4 if h else 0)
        ww.reg(init-6,5,(1<<10)+64+2*h-1);ww.reg(init-5,11,(1<<11)+64+2*h-1)
        ww.reg(init-4,13,0xfeb5);ww.ins(init-3,wr2=1,wr5=2)
        ww.reg(init-1,5,(1<<12)+64+2*h-1);ww.reg(init,11,(1<<13)+64+2*h-1)
        ww.ins(init+1,wr2=3,wr5=4);ww.reg(init+3,13,0xfe6e)
        for n in range(8):
            ww.ins(d+10+4*n,wr2=0)
            ww.ins(d+12+4*n,wr2=0,alu0=9,rd0=0,rd1=0,alu1=0,wr3=1+n%4,rd3=1+n%4,rd4=5)
        ww.ins(d+32,wr5=1)
        ww.ins(d+42,alu0=9,rd0=0,rd1=0,alu1=9,rd3=1,rd4=1)
        ww.reg(d+44,13,0xfe87);ww.ins(d+45,wr2=1,wr5=2)
        ww.reg(d+47,13,0xfea9);ww.ins(d+48,wr2=3,wr5=4);ww.reg(d+50,13,0xfe6e)
        for n in range(8):
            ww.ins(d+54+4*n,wr2=0)
            ww.ins(d+56+4*n,alu0=9,rd0=0,rd1=0,alu1=0,wr3=1+n%4,rd3=1+n%4,rd4=5)
        for b in range(4):ww.reg(d+86+b,7+b,(1<<(18+b))+31+4*h)
        ww.reg(d+90,13,0xfe87);ww.ins(d+91,wr2=1,wr5=2)
        ww.reg(d+93,13,0xfea9);ww.ins(d+94,wr2=3,wr5=4);ww.reg(d+96,13,0xfe6e)
        for i in range(16):
            ww.ins(d+125+4*i,wr2=0)
            ww.ins(d+127+4*i,alu0=9,rd0=0,rd1=0,alu1=0,wr3=1+i%4,rd3=1+i%4,rd4=5)
        # No stage record is inferred from a timeout; each writer emits its count.
        if prepare_wo and h==1:
            ww.reg(d+108,7,(1<<25)+518);ww.reg(d+109,8,33)
            ww.reg(d+189,13,0xfe87);ww.ins(d+190,wr2=0,wr5=6)
            ww.ins(d+192,alu0=9,rd0=6,rd1=6,alu1=9,rd3=0,rd4=0)
        else:
            ww.reg(d+189,5,(1<<25)+517+h);ww.reg(d+190,11,33)
            ww.reg(d+191,13,0xfeb5);ww.ins(d+192,wr2=0,wr5=6)
            ww.ins(d+194,alu0=9,rd0=6,rd1=6,alu1=9,rd3=0,rd4=0)
        # Selection is an actual reduction of all eight P values, not a host oracle.
        sel.pair(d+32,0,3,1,4,osel=0xff00)
        sel.ins(d+37,wr2=6,wr5=5);sel.reg(d+39,13,0xff5e)
        for n in range(8):
            b=d+54+4*n
            sel.ins(b,wr2=0)
            sel.ins(b+2,alu0=1,wr0=1,rd0=6,rd1=0)
            sel.ins(b+4,alu0=8,wr0=2,rd0=4,rd1=1)
            sel.ins(b+5,alu0=0,wr0=4,rd0=4,rd1=5)
            sel.ins(b+7,alu0=9,wr0=3,rd0=3,rd1=2)
        sel.ins(d+92,alu1=9,rd3=3,rd4=3)
        sel.ins(d+185,wr2=0);sel.ins(d+187,alu1=9,rd3=0,rd4=0)
        if prepare_wo and h==1:
            for lane,p in enumerate([rr,calc,ww,sel]):
                for t,a,v in zip([85,86,88,89] if lane==0 else [92,93,94,95] if lane==1 else [112,113,114,115],[5,6,9,10],[0,0,4,1<<(18+lane)]):p.reg(d+t,a,v)
    end=first+198+(194 if prepare_wo else 196)
    programs=[rr.program(end),calc.program(end),ww.program(end),sel.program(end)]
    programs[0].labels['head1_init']=first+198-15
    for h in range(2):programs[1].labels['common_v'+str(h)]=first+198*h+114
    return programs

def projection_routes(qkv):
    routes=[('upu0.tx0','udm.p4.mra'),('upu1.tx0','udm.p0.mra')]
    for l in range(4):
        routes += [(f'udm.p{4+l}.mrd',f'tpu.ib{l}'),(f'udm.p{l if qkv else 8+l}.mrd',f'tpu.ia{l}'),
          (f'tpu.oc{l}',f'upu{4+l}.rx0'),('upu2.tx0',f'upu{4+l}.rx1'),
          (f'upu{4+l}.tx0',f'udm.p{8+l}.mwd'),(f'upu{4+l}.tx1',f'udm.p{8+l}.mwa')]
    return routes

def qk_routes():
    return [('upu1.tx0','udm.p14.mra'),('udm.p14.mrd','upu0.rx0'),('upu2.tx0','udm.p12.mra'),
      ('udm.p12.mrd','upu0.rx1'),('upu0.tx0','upu3.rx0'),('upu3.tx0','udm.p15.mwa'),('upu3.tx1','udm.p15.mwd')]

def post_routes():
    return [('upu4.tx0','udm.p13.mra'),('udm.p13.mrd','upu5.rx0'),('upu4.tx1','upu5.rx1'),
      ('upu5.tx0','upu6.rx0'),('upu5.tx1','upu7.rx0'),('upu7.tx0','upu4.rx1'),
      ('upu6.tx0','udm.p10.mwd'),('upu6.tx1','udm.p10.mwa')]

class NativeTimeline:
    def __init__(self,name):self.p=NP(name);self.time=0
    def at(self,t):
        gap=t-self.time;assert gap>=0,(self.p.name,self.time,t)
        if gap>=8:native_wait(self.p,gap)
        else:
            for _ in range(gap):self.p.ins()
        self.time=t
    def reg(self,a,v):self.p.reg(a,v);self.time+=1
    def nop(self):self.p.ins();self.time+=1

def relocate_hp_cp(line,cp_delta,dp_delta,cut=None,shift=0):
    name=line[:line.index('(')];fields=line[line.index('(')+1:-2].split(',')
    fields[-1]=str(int(fields[-1])+dp_delta)
    if name=='cpi_pcs' and ('M01_ADDR' in line or 'M00_ADDR' in line or fields[2:4]==['0','0']):
        value=int(fields[-2]);fields[-2]=str(value+cp_delta+(shift if cut is not None and value>=cut else 0))
    return name+'('+','.join(fields)+');'

def splice_heavy_wait(p,at,cycles):
    dummy=HP();dummy.cp=[];dummy.wait(cycles);n=len(dummy.cp)
    before=[relocate_hp_cp(s,0,0,at,n) for s in p.cp[:at]]
    after=[relocate_hp_cp(s,0,0,at,n) for s in p.cp[at:]]
    extra=[relocate_hp_cp(s,at,0) for s in dummy.cp]
    p.cp=before+extra+after

def heavy_join(parts):
    out=HP();out.cp=out.cp[:2]+[cjump(0)]*len(parts);out.dp=[];entries=[]
    for p in parts:
        cb=len(out.cp);db=len(out.dp);entries.append(len(entries)+2);out.cp[entries[-1]]=cjump(cb+2,db);out.dp.extend(p.dp)
        out.cp.extend(relocate_hp_cp(s,cb,db) for s in p.cp[:-1])
        out.cp.extend([f'cpi_reg({BT}RADR_STAT1_MASK1,0,{db});',f"cpi_reg({BT}RADR_STAT1_MASK2,16'h0100,{db});",
          f'cpi_pcs(0,{BT}M10_BT,{BT}M01_IDLT,{BT}M00_PLS0,0,{db});'])
    return out,entries

def native_stage_record(p,lane,count,stagger=False):
    # Replace the old terminal; data already entered its own TX FIFO.
    p.rows.pop();p.ins()
    p.ins(alu0=2,wr0=5,rd0=4,rd1=4);p.ins()
    p.ins(alu0=1,wr0=5,rd0=0,rd1=5);p.ins()
    p.reg(6,(1<<25)+512+lane);p.reg(13,0xfe65);p.ins(wr5=3);p.ins()
    if stagger:
        for _ in range(lane):p.ins()
    p.ins(alu0=9,alu1=8,rd0=4,rd1=4,rd3=3,rd4=5)
    for _ in range(3):p.ins()
    p.ins(halt=True)
    return p


def projection_descriptors6(groups):
    p=HP();p.reg(9,4);p.reg(10,0);elapsed=len(p.cp)
    for g in range(groups):
        if g%4==0:
            if g<8:base=(1<<24)+4*g
            else:
                k=g%8;base=(1<<(22+(g//8-1)))+112+512*(k//4)+4*(k%4)
            p.reg(11,base-4);p.issue(dop(g3=(3,5,5)));p.issue(dop());elapsed+=3
        target=30+48*g;gap=target-elapsed
        if gap>=12:p.wait(gap)
        else:p.cp.extend([cstep(0)]*gap)
        elapsed=target;p.issue(dop(tx0=4,g3=(3,5,5)));elapsed+=1
    return p.stop()


def raw_dot_writer():
    """写原始dot到bank15[272..287]，不执行max；末标记另写519。"""
    p=HP();p.dp[0]=dop(g0=(1,5,5))
    for h in range(2):
        p.pad(12 if h==0 else 244)
        for r,v in [(1,0),(9,1),(10,0),(11,(1<<25)+272+8*h-1)]:p.reg(r,v)
        p.issue(dop(g3=(3,5,5)))
        for n in range(8):
            c=98+198*h+16*n;p.pad(c-4)
            for _ in range(2):p.issue(dop(hi=(3,3,3,1),g0=(1,5,5)))
            p.pad(c);p.issue(dop(tx0=4,tx1=5,g0=(1,5,5),g3=(3,5,5)));p.issue(dop(g0=(1,5,5)))
    p.pad(430)
    for r,v in [(11,(1<<25)+519),(9,0),(0,1),(1,0)]:p.reg(r,v)
    for _ in range(4):p.issue(dop(g0=(0,5,5),g3=(3,5,5)))
    p.issue(dop(tx0=4,tx1=1,g0=(0,5,5),g3=(3,5,5)));p.issue(dop())
    return p.stop()

def native_join(parts,zero_mode=None):
    out=NP('joined');entries=[]
    for k,p in enumerate(parts):
        base=len(out.rows);entries.append(base+2)
        for name,args in p.rows[:-1]:
            aa=args.copy()
            if name=='upu_medm_opr':
                aa=[(a[0]+str(k)+'_'+a[1:]) if isinstance(a,str) and a.startswith(('@','~')) else a for a in aa]
            out.rows.append((name,aa))
        for s,v in p.labels.items():out.labels[str(k)+'_'+s]=base+v
        waiting=len(out.rows);out.reg(3,0x4000);out.op(st=1,b0=1,b1=3)
        if k==0 and zero_mode=='reader':
            out.labels['2_zero1']=waiting;out.labels['2_zero0']=len(out.rows)
            native_wait(out,74);out.jump('2_head1_init')
        if k==1 and zero_mode=='math':
            # code=0的carry已落下，STAT未命中时按pc+value跳回本head。
            # 岛位于停驻指令后，正常路径不会进入；所有立即数仍是9位。
            for h in range(2):
                out.labels['2_zero'+str(h)]=len(out.rows)
                out.reg(13,0xfe55);out.op(st=1,b0=2,target='~2_common_v'+str(h))
    # Initial reset reaches the same ID dispatcher as subsequent invocations.
    out.rows[1]=('upu_medm_opr',[0,1,1,3,0,63,63,*([7]*12)])
    return out,entries

def coordinator():
    p=HP();p.dp[0]=dop(g0=(1,5,5));time=3
    def reg(r,v):
        nonlocal time;p.reg(r,v);time+=1
    def issue(**kw):
        nonlocal time;p.issue(dop(**dict(dict(g0=(1,5,5)),**kw)));time+=1
    def at(t):
        nonlocal time
        gap=t-time;assert gap>=0,(time,t)
        if gap>=12:p.wait(gap)
        else:
            for _ in range(gap):issue()
        time=t
    reg(9,1);reg(10,0);reg(1,24)
    def read_check(address,expected):
        nonlocal time
        reg(1,expected);reg(11,(1<<25)+address-1);issue(g3=(3,5,5));issue()
        start=time;issue(tx0=4)
        at(start+4)
        for _ in range(3):issue(hi=(3,3,3,1))
        at(start+8);issue(g0=(1,3,5))
        at(start+10)
        p.cp.append(f'cpi_reg({BT}RADR_STAT1_MASK1,16,0);');time+=1
        p.cp.append(f'cpi_pcs(0,{BT}M10_BF,{BT}M01_ADDR,{BT}M00_PLS1,{len(p.cp)},0);');time+=1
    for address,value in [(512,24),(513,24),(514,24),(515,24),(516,18),(517,33)]:read_check(address,value)
    at(134);read_check(518,33)
    reg(11,47);issue(g3=(3,5,5));issue()
    first=time
    for g in range(8):at(first+56*g);issue(tx0=4,g3=(3,5,5))
    at(632)
    for address in range(512,516):read_check(address,8)
    at(702)
    for r,v in [(9,0),(11,(1<<25)+519),(0,1),(1,0)]:reg(r,v)
    for _ in range(4):issue(g0=(0,5,5),g3=(3,5,5))
    issue(tx0=4,tx1=1,g0=(0,5,5),g3=(3,5,5));issue()
    p.labels['descriptor_time']=first;p.labels['done_time']=time
    return p.stop()

def full_program():
    # QKV and Wo preserve the measured TPU two-token protocol.
    qkv_heavy=[HP(),vector_reader(0x0c003c00,24),projection_descriptors(24),parked()]
    qkv_heavy[0].cp=CURRENT_W_CP.copy();qkv_heavy[0].dp=CURRENT_W_DP.copy();qkv_heavy[0].stop()
    qk_heavy=[stream_scores(),stream_q_addresses(),stream_k_addresses(),stream_max_writer()]
    # Emit the QK stage record after all score/max publications.
    qk3=qk_heavy[3];qk3.cp.pop();qk3.issue(dop())
    for r,v in [(11,(1<<25)+516),(9,0),(0,18),(1,0)]:qk3.reg(r,v)
    for _ in range(4):qk3.issue(dop(g0=(0,5,5),g3=(3,5,5)))
    qk3.issue(dop(tx0=4,tx1=1,g0=(0,5,5),g3=(3,5,5)));qk3.issue(dop());qk3.stop()
    wo_w=HP();wo_w.cp=[s.replace('1334','438') for s in CURRENT_W_CP]
    wo_w.dp=[s.replace('0c03bfff','0c03c2ff') for s in CURRENT_W_DP];wo_w.stop();splice_heavy_wait(wo_w,24,42)
    wo_heavy=[wo_w,vector_reader(0x0c3c0020,8),coordinator(),parked()]
    heavy=[];he=[]
    for u in range(4):
        p,e=heavy_join([qkv_heavy[u],qk_heavy[u],wo_heavy[u]]);heavy.append(p);he.append(e)
    post=postprocess_programs(80,True);native=[];ne=[]
    for l in range(4):
        wo=native_stage_record(native_projection(8,l,True,True,True,True),l,8,True)
        qkv=native_stage_record(native_projection(24,l,tracked=True),l,24)
        p,e=native_join([wo,qkv,post[l]],'reader' if l==0 else 'math' if l==1 else None);native.append(p);ne.append(e)
    tq=tensor_projection(24);tw=tensor_projection(8)
    prefix=NP('hold');prefix.reg(16,0xbf80);native_wait(prefix,40);prefix.reg(16,0xbfb3)
    cut=30;tw.rows[cut:cut]=prefix.rows
    tw.labels={k:v+(len(prefix.rows) if v>=cut else 0) for k,v in tw.labels.items()}
    tpu,te=native_join([tq,tw])
    # DSW transitions retain old in-flight routes until their last accepted token.
    ds=NativeTimeline('dsw');previous=[0]*14
    def routes_at(t,routes):
        nonlocal previous
        ds.at(t);words=route_words(routes)
        for i,v in enumerate(words):
            if v!=previous[i]:ds.p.emit('dsw_medm_reg',0,16+i,f"32'h{v:08x}");ds.time+=1
        previous=words
    routes_at(0,projection_routes(True))
    old_outputs=[r for r in projection_routes(True) if r[0].startswith('tpu.') or (r[0].startswith('upu') and int(r[0][3])>=4)]
    routes_at(1432,qk_routes()+old_outputs)
    ctrl_read=[('upu2.tx0','udm.p3.mra'),('udm.p3.mrd','upu2.rx0')]
    routes_at(1472,qk_routes()+post_routes())
    routes_at(1900,[r for r in qk_routes()+post_routes() if not r[0].startswith('upu2.tx')]+ctrl_read)
    prefetch=[('upu0.tx0','udm.p4.mra')]+[(f'udm.p{4+l}.mrd',f'tpu.ib{l}') for l in range(4)]
    routes_at(2000,post_routes()+ctrl_read+prefetch)
    wo_routes=[r for r in projection_routes(False) if r[0]!='upu2.tx0']
    routes_at(2076,wo_routes+ctrl_read)
    routes_at(2086,projection_routes(False))
    routes_at(2568,[r for r in projection_routes(False) if r[0]!='upu2.tx0']+ctrl_read)
    routes_at(2638,[r for r in wo_routes if r[0]!='upu1.tx0']+[('upu2.tx0','udm.p3.mwa'),('upu2.tx1','udm.p3.mwd')])
    ds.at(2670);ds.p.ins(halt=True)
    # UCTL IDs select preloaded images; host never reloads between stages.
    ct=NativeTimeline('uctl');ids=[he[u][0] for u in range(4)]+[ne[l][1] for l in range(4)]+[te[0],0,2,0,0]
    def set_ids():
        for a,ports in [(0x16,[0,1,2]),(0x17,[3,4,5]),(0x18,[6,7,8]),(0x19,[9,10,11])]:
            ct.reg(a,sum(ids[u]<<(10*i) for i,u in enumerate(ports)))
    set_ids()
    ct.reg(0x19,0xc00);ct.reg(0x19,0x800)
    def launch(t,ports):
        ct.at(t);ct.reg(0x15,sum(1<<(2*u) for u in ports))
        for _ in range(4):ct.nop()
        ct.reg(0x15,0)
    ct.at(48);ct.reg(0x15,0x55);ct.reg(0x15,sum(1<<(2*u) for u in range(9)))
    for _ in range(4):ct.nop()
    ct.reg(0x15,0)
    ct.at(1435)
    for u in range(4):ids[u]=he[u][1]
    set_ids();launch(1439,list(range(4)))
    ct.at(1602)
    for l in range(4):ids[4+l]=ne[l][2]
    set_ids();launch(1606,list(range(4,8)))
    ct.at(1935);ids[2]=he[2][2];set_ids();launch(1939,[2])
    ct.at(2001);ids[0]=he[0][2];ids[1]=he[1][2];ids[8]=te[1];set_ids()
    ct.at(2005);ct.reg(0x15,1);ct.reg(0x15,(1<<16)+1)
    for _ in range(4):ct.nop()
    ct.reg(0x15,0)
    launch(2047,[1])
    ct.at(2075)
    for l in range(4):ids[4+l]=ne[l][0]
    set_ids();launch(2079,list(range(4,8)))
    ct.at(2670);ct.p.emit('upu_medm_reg',15,15,0);ct.p.ins()
    source,budget=render(heavy,native,tpu,ds.p,ct.p,'full')
    budget.update({'heavy_entries':he,'native_entries':ne,'tpu_entries':te,'coordinator':wo_heavy[2].labels,
      'schedule':{'qk_start':1439,'post_start':1606,'W_prefetch_start':2005,'TPU_prefetch_start':2006,'A_start':2047,'Wo_native_start':2079}})
    return source,budget
def single_upt_projection(include_qkt=False, period=6):
    """本轮阶段模式；period=7只作同范围基线，旧完整程序不变。"""
    assert period in (6,7)
    if period==6:
        qkv=[weight_reader6(24),vector_reader6(0x0c003c00,24),projection_descriptors6(24),parked()]
        native=[native_projection6(24,l) for l in range(4)];tpu=tensor_projection6(24)
    else:
        w=HP();w.cp=CURRENT_W_CP.copy();w.dp=CURRENT_W_DP.copy()
        qkv=[w.stop(),vector_reader(0x0c003c00,24),projection_descriptors(24),parked()]
        native=[native_projection(24,l) for l in range(4)];tpu=tensor_projection(24)
    mode='qkv_qkt' if include_qkt else 'qkv6'
    qk_start=92+191*period+10
    if not include_qkt:
        qkv[3]=done_program(1220 if period==6 else 1412)
        dsw=NP('dsw')
        routes=projection_routes(True)+[('upu3.tx0','udm.p15.mwa'),('upu3.tx1','udm.p15.mwd')]
        for i,v in enumerate(route_words(routes)):dsw.emit('dsw_medm_reg',0,16+i,f"32'h{v:08x}")
        dsw.emit('dsw_medm_opr',0,0,1,0,0,63,63,*([7]*12))
        source,budget=render(qkv,native,tpu,dsw,control(1600),mode)
    else:
        following=[stream_scores(raw=True),stream_q_addresses(),stream_k_addresses(),raw_dot_writer()]
        heavy=[];entries=[]
        for a,b in zip(qkv,following):
            joined,e=heavy_join([a,b]);heavy.append(joined);entries.append(e)
        ds=NativeTimeline('dsw');previous=[0]*14
        def routes_at(t,routes):
            nonlocal previous
            ds.at(t);words=route_words(routes)
            for i,v in enumerate(words):
                if v!=previous[i]:ds.p.emit('dsw_medm_reg',0,16+i,f"32'h{v:08x}");ds.time+=1
            previous=words
        routes_at(0,projection_routes(True))
        outputs=[r for r in projection_routes(True) if r[0].startswith('tpu.') or (r[0].startswith('upu') and int(r[0][3])>=4)]
        routes_at(qk_start-7,qk_routes()+outputs)
        ds.at(qk_start+470);ds.p.ins(halt=True)
        ct=NativeTimeline('uctl');ids=[e[0] for e in entries]+[2]*5+[0,2,0,0]
        def set_ids():
            for address,ports in [(0x16,[0,1,2]),(0x17,[3,4,5]),(0x18,[6,7,8]),(0x19,[9,10,11])]:
                ct.reg(address,sum(ids[u]<<(10*i) for i,u in enumerate(ports)))
        set_ids();ct.reg(0x19,0xc00);ct.reg(0x19,0x800)
        ct.at(48);ct.reg(0x15,0x55);ct.reg(0x15,sum(1<<(2*u) for u in range(9)))
        for _ in range(4):ct.nop()
        ct.reg(0x15,0)
        ct.at(qk_start-4)
        for u in range(4):ids[u]=entries[u][1]
        set_ids();ct.at(qk_start);ct.reg(0x15,0x55)
        for _ in range(4):ct.nop()
        ct.reg(0x15,0)
        ct.at(qk_start+520);ct.p.emit('upu_medm_reg',15,15,0);ct.p.ins()
        source,budget=render(heavy,native,tpu,ds.p,ct.p,mode)
        budget['heavy_entries']=entries
    budget.update({'projection_period':period,'expected_first_A':92,
                   'qk_start':qk_start if include_qkt else None,
                   'raw_dot_bank':15,'raw_dot_offset':272 if include_qkt else None})
    if include_qkt:
        source=source.replace('integer z;', '// Revision: r0p1 / 2026-10-27 / ym+gpt-6-astra: single-UPT QKV to raw QK.\ninteger z;',1)
    return source,budget


def build(mode,projection_period=6):
    assert mode in ("wo","qk","qkv","qkv6","qkv_qkt","post","full")
    if mode in ('qkv6','qkv_qkt'):return single_upt_projection(mode=='qkv_qkt',projection_period)
    if mode=='full':return full_program()
    if mode=='post':
        routes=[('upu4.tx0','udm.p13.mra'),('udm.p13.mrd','upu5.rx0'),('upu4.tx1','upu5.rx1'),
                ('upu5.tx0','upu6.rx0'),('upu5.tx1','upu7.rx0'),('upu7.tx0','upu4.rx1'),
                ('upu6.tx0','udm.p10.mwd'),('upu6.tx1','udm.p10.mwa'),('upu3.tx0','udm.p15.mwa'),('upu3.tx1','udm.p15.mwd')]
        dsw=NP('dsw')
        for i,v in enumerate(route_words(routes)):dsw.emit('dsw_medm_reg',0,16+i,f"32'h{v:08x}")
        dsw.emit('dsw_medm_opr',0,0,1,0,0,63,63,*([7]*12))
        native=[];entry=[]
        for lane,post in enumerate(postprocess_programs()):
            n,e=native_join([np_park(),np_park(),post],'reader' if lane==0 else 'math' if lane==1 else None)
            native.append(n);entry.append(e[2])
        ctl=control(950)
        ctl.rows[2]=('upu_medm_reg',[0,0x17,f"32'h{2+(entry[0]<<10)+(entry[1]<<20):08x}"])
        ctl.rows[6]=('upu_medm_reg',[0,0x18,f"32'h{entry[2]+(entry[3]<<10):08x}"])
        return render([parked(),parked(),parked(),done_program(750)],native,np_park(),dsw,ctl,mode)
    if mode=="qk":
        heavy=[stream_scores(),stream_q_addresses(),stream_k_addresses(),stream_max_writer()]
        routes=[("upu1.tx0","udm.p14.mra"),("udm.p14.mrd","upu0.rx0"),("upu2.tx0","udm.p12.mra"),("udm.p12.mrd","upu0.rx1"),
                ("upu0.tx0","upu3.rx0"),("upu3.tx0","udm.p15.mwa"),("upu3.tx1","udm.p15.mwd")]
        dsw=NP("dsw")
        for i,v in enumerate(route_words(routes)):dsw.emit("dsw_medm_reg",0,16+i,f"32'h{v:08x}")
        dsw.emit("dsw_medm_opr",0,0,1,0,0,63,63,*([7]*12))
        return render(heavy,[np_park() for _ in range(4)],np_park(),dsw,control(900),mode)
    heavy=[parked() for _ in range(4)]
    w=HP();w.cp=CURRENT_W_CP.copy();w.dp=CURRENT_W_DP.copy()
    qkv=mode=='qkv';groups=24 if qkv else 8
    if not qkv:
        w.cp=[s.replace("1334","438") for s in w.cp]
        w.dp=[s.replace("0c03bfff","0c03c2ff") for s in w.dp]
    heavy[0]=w.stop()
    heavy[1]=vector_reader(0x0c003c00 if qkv else 0x0c3c0020,groups)
    d=HP()
    for r,v in [(11,47),(9,1),(10,0)]:d.reg(r,v)
    d.issue(dop(g3=(3,5,5)));d.issue(dop())
    for g in range(8):d.pad(30+56*g);d.issue(dop(tx0=4,g3=(3,5,5)))
    heavy[2]=projection_descriptors(groups) if qkv else d.stop();heavy[3]=done_program(1600 if qkv else 620)
    native=[native_projection(groups,l,not qkv) for l in range(4)]
    tpu=tensor_projection(groups)
    routes=[("upu0.tx0","udm.p4.mra"),("upu1.tx0","udm.p0.mra")]
    for l in range(4):
        routes += [(f"udm.p{4+l}.mrd",f"tpu.ib{l}"),(f"udm.p{l if qkv else 8+l}.mrd",f"tpu.ia{l}"),
                   (f"tpu.oc{l}",f"upu{4+l}.rx0"),("upu2.tx0",f"upu{4+l}.rx1"),
                   (f"upu{4+l}.tx0",f"udm.p{8+l}.mwd"),(f"upu{4+l}.tx1",f"udm.p{8+l}.mwa")]
    routes += [("upu3.tx0","udm.p15.mwa"),("upu3.tx1","udm.p15.mwd")]
    dsw=NP("dsw")
    for i,v in enumerate(route_words(routes)):dsw.emit("dsw_medm_reg",0,16+i,f"32'h{v:08x}")
    dsw.emit("dsw_medm_opr",0,0,1,0,0,63,63,*([7]*12))
    return render(heavy,native,tpu,dsw,control(1800 if qkv else 900),mode)
def render(heavy,native,tpu,dsw,uctl,mode):
    tasks=[];initial=[];budget={"mode":mode,"cp":[],"dp":[],"native":[],"routes":{}}
    for u,p in enumerate(heavy):
        for kind,rows,handle,width in [("cp",p.cp,"cp_iram_hex",8),("dp",p.dp,"dp_iram_hex",19)]:
            assert len(rows)<=1024,(u,kind,len(rows))
            name=f"upu{u}_{kind}_prog";tasks+=["task "+name+"; begin",*rows,"end endtask"]
            key=f"UPU{u}_{'C' if kind=='cp' else 'D'}IRAM_INITF"
            initial += [f'{handle}=$fopen({key},"w");',name+"();",
                        f'for(z={len(rows)};z<1024;z=z+1)$fdisplay({handle},"%0{width}h",0);',f"$fclose({handle});"]
            budget[kind].append(len(rows))
    for i,p in enumerate([*native,tpu,dsw,uctl]):
        name=f"native{i}" if i<4 else ["tpu","dsw","uctl"][i-4]
        rows=p.text();assert len(rows)<1024,(name,len(rows));budget["native"].append(len(rows))
        tasks += ["task "+name+"; begin",*rows,"end endtask"]
        key=f"UPU{i+4}_CIRAM_INITF" if i<4 else ["TPU_CIRAM_INITF","DSW_IRAM_INITF","UCTL_IRAM_INITF"][i-4]
        handle="dsw_medm_hex" if i==5 else "upu_medm_hex"
        initial += [f'{handle}=$fopen({key},"w");',name+"();",
                    f'for(z={len(rows)};z<1024;z=z+1)$fdisplay({handle},"%016h",64\'h0);',f"$fclose({handle});"]
    text="// Description: ah31 MHA current integer stream.\n// Revision: r0p0 / 2026-10-20 / ym+gpt-6-astra: streaming implementation.\ninteger z; integer A0_CntMisc_cfg0_loop=16'h0161;\n"
    return text+"\n".join(tasks+["initial begin",*initial,"end"])+"\n",budget
def fixture(scenario):
    rng=random.Random(20261020)
    b=[[(0x91370000+bank*2048+i)&MASK for i in range(1024)] for bank in range(16)]
    x=[1]+[0]*31
    w=[[0]*1024 for _ in range(4)]
    scores=[[10]*8 for _ in range(2)];scores[0][2]=9;scores[1][7]=9
    if scenario=="selected0":scores=[[9]+[10]*7 for _ in range(2)]
    elif scenario=='sum_zero':scores=[[10]*8 for _ in range(2)]
    elif scenario=="selected7":scores=[[10]*7+[9] for _ in range(2)]
    elif scenario in ("zero_heads","head0_zero","head1_zero"):
        for h in range(2):
            if scenario=="zero_heads" or scenario==f"head{h}_zero":scores[h]=[9,10,9,10,10,10,10,10]
    elif scenario=="sum_int32_min":
        top=(1<<30)-1;scores=[[0,0,top-2,top,top,top,top,top],[top,top,top,top,top,top-2,0,0]]
    elif scenario not in ("regular","random","unsigned_wrap","y_int32_max"):raise ValueError(scenario)
    for h in range(2):
        w[0][16*h]=1;w[1][16*h]=4*scores[h][7]
        for n in range(8):
            for d in range(16):
                b[12][512*h+16*n+d]=4*scores[h][n] if d==0 else 0
                b[13][512*h+16*n+d]=101+100*h+7*n+d
    w[2][:32]=[10+j for j in range(32)]
    w[3]=[rng.randrange(8) for _ in range(1024)]
    if scenario=="random":
        x=[rng.randrange(1,4) for _ in range(32)]
        w=[[rng.randrange(8) for _ in range(1024)] for _ in range(4)]
        for h in range(2):
            for n in range(7):
                for d in range(16):
                    b[12][512*h+16*n+d]=rng.randrange(1,33)
                    b[13][512*h+16*n+d]=rng.randrange(1,257)
    elif scenario=="unsigned_wrap":
        x[0]=MASK
        for p in range(3):w[p][:32]=[(-v)&MASK for v in w[p][:32]]
    elif scenario=="y_int32_max":
        b[13][32]=(1<<31)-1
        w[3]=[int(i==j) for i in range(32) for j in range(32)]
    for i,v in enumerate(x):b[i%4][i//4]=v
    for p in range(4):
        for i in range(32):
            for j in range(32):b[4+i%4][256*p+32*(j//4)+4*(i//4)+j%4]=w[p][32*i+j]
    for i in range(8):b[15][512+i]=0
    return b
def preflight(vals):
    def signed(v):return v-(1<<32) if v&(1<<31) else v
    def checked(v,where):
        if not -(1<<31)<=v<(1<<31):raise ValueError(f"原C signed越界: {where}={v}")
        return v
    projected=[[sum(vals["x"][i]*vals[name][32*i+j] for i in range(32))&MASK for j in range(32)] for name in ("wq","wk","wv")]
    q,k,v=projected
    kc=vals["k_cache"].copy();vc=vals["v_cache"].copy()
    for j in range(32):kc[512*(j//16)+112+j%16]=k[j];vc[512*(j//16)+112+j%16]=v[j]
    aa=[]
    for h in range(2):
        ss=[(sum(q[16*h+d]*kc[512*h+16*n+d] for d in range(16))&MASK)>>2 for n in range(8)]
        mm=max(ss);ww=[checked(x-mm,"delta") for x in ss];total=0
        for x in ww:total=checked(total+x,"sum_prefix")
        if total==0:raise ValueError("原C非法sum=0")
        pp=[abs(x)//abs(total) for x in ww]
        for d in range(16):
            acc=0
            for n in range(8):acc=checked(acc+checked(pp[n]*signed(vc[512*h+16*n+d]),"PV_product"),"PV_prefix")
            aa.append(acc)
    for j in range(32):
        acc=0
        for i in range(32):acc=checked(acc+checked(aa[i]*signed(vals["wo"][32*i+j]),"Wo_product"),"Wo_prefix")
def cref(folder,banks):
    vals={"x":[banks[i%4][i//4] for i in range(32)],
          "k_cache":banks[12].copy(),"v_cache":banks[13].copy(),"q":banks[14][:32],
          "scaled_score":banks[15][:128],"max_score":banks[15][256:260],
          "score_work":[banks[i%4][64+i//4] for i in range(128)],"sum":banks[15][260:264],
          "normalized_score":[banks[i%4][16+i//4] for i in range(128)],
          "attn_out":[banks[8+i%4][32+i//4] for i in range(32)],"y":[banks[8+i%4][48+i//4] for i in range(32)]}
    for p,n in enumerate(["wq","wk","wv","wo"]):
        vals[n]=[banks[4+i%4][256*p+32*(j//4)+4*(i//4)+j%4] for i in range(32) for j in range(32)]
    preflight(vals)
    lib=folder/"reference.so"
    execute(["gcc","-std=c11","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-fsanitize=undefined",
             "-fno-sanitize-recover=all",HERE/"ah33_mha_decode.c","-lm","-o",lib],folder,folder/"reference_build.log")
    names=["x","wq","wk","wv","wo","k_cache","v_cache","q","scaled_score","max_score","score_work","sum","normalized_score","attn_out","y"]
    results=[]
    for function in ["mha_decode","mha_decode_readable"]:
        bufs={n:(ctypes.c_uint32*len(vals[n]))(*vals[n]) for n in names}
        f=getattr(ctypes.CDLL(str(lib)),function);f.argtypes=[ctypes.c_void_p]*15;f.restype=None
        f(*(ctypes.cast(bufs[n],ctypes.c_void_p) for n in names))
        results.append({n:list(bufs[n]) for n in names})
    assert results[0]==results[1],"两份独立C不一致"
    write(folder/"reference.json",json.dumps(results[0],indent=2)+"\n")
    return results[0]
def parse_trace(folder):
    traces=defaultdict(list)
    for line in (folder/"run/out/mha_trace.txt").read_text().splitlines():
        f=line.split()
        if not f:continue
        if f[0]=="ROM":continue
        if f[0]=="END":traces["END"].append(list(map(int,f[1:])));continue
        if f[0] in ("D","W","R","M","N","NI","H","C"):
            traces[f[0]].append([int(f[1]),int(f[2]),*[None if re.search("[xz]",v,re.I) else int(v,16) for v in f[3:]]])
        else:traces[f[0]].append([int(f[1]),*[None if re.search("[xz]",v,re.I) else int(v,16) for v in f[2:]]])
    return traces
def check_qk(folder,banks,ref,budget):
    tr=parse_trace(folder)
    scores=[r[3] for r in tr["W"] if r[1]==15 and 0<=r[2]<16]
    pairs=[r for r in tr["D"] if r[1]==70 and r[3]==1]
    g={"score_values":scores==ref["scaled_score"][:16],"score_count":len(scores)==16,
       "max_values":[r[3] for r in tr['W'] if r[1]==15 and r[2] in (256,257)]==ref['max_score'][:2],
       "q_reads":len([r for r in tr["R"] if r[1]==14])==256,
       "K_reads":len([r for r in tr["R"] if r[1]==12])==256}
    report={"result":"PASS" if all(g.values()) else "FAIL","scope":"QK score component only","gates":g,"actual_score":scores,
            "expected_score":ref["scaled_score"][:16],"score_cycles":[r[0] for r in pairs],"budget":budget,"model_sha256":sha(MODEL)}
    write(folder/"report.json",json.dumps(report,indent=2)+"\n");print(json.dumps(report),flush=True)
    return int(not all(g.values()))

def check_qkv(folder,banks,ref,budget):
    tr=parse_trace(folder);actual=[None]*16384
    for line in (folder/'run/out/mha_final_memory.txt').read_text().splitlines():
        b,a,v=line.split();actual[1024*int(b)+int(a)]=int(v,16) if not re.search('[xz]',v,re.I) else None
    expected=[row.copy() for row in banks]
    expected[14][:32]=ref['q'];expected[12]=ref['k_cache'];expected[13]=ref['v_cache'];expected[15][519]=1
    flat=[v for row in expected for v in row]
    a=[r[0] for r in tr['T'] if r[1]==1]
    g={'all_RAM':actual==flat,'A192':len(a)==192,'II7':[y-x for x,y in zip(a,a[1:])]==[7]*191,
       'writes97':len(tr['W'])==97,'quiet':all(v==0 for v in tr['F'][-1][1:])}
    report={'result':'PASS' if all(g.values()) else 'FAIL','mode':'qkv','gates':g,'first_A':a[0] if a else None,
      'last_A':a[-1] if a else None,'writes':tr['W'],'first_difference':next(((i,x,y) for i,(x,y) in enumerate(zip(actual,flat)) if x!=y),None),
      'budget':budget,'model':str(MODEL),'model_sha256':sha(MODEL)}
    write(folder/'report.json',json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return int(not all(g.values()))


def check_single_upt(folder,banks,ref,budget):
    """六拍阶段合同；旧check_qkv/check_full的七拍合同不变。"""
    tr=parse_trace(folder);include_qkt=budget['mode']=='qkv_qkt'
    expected=[row.copy() for row in banks]
    expected[14][:32]=ref['q'];expected[12]=ref['k_cache'].copy();expected[13]=ref['v_cache'].copy()
    expected[15][519]=1
    raw=[]
    if include_qkt:
        raw=[sum(ref['q'][16*h+d]*ref['k_cache'][512*h+16*n+d] for d in range(16))&MASK
             for h in range(2) for n in range(8)]
        assert [v>>2 for v in raw]==ref['scaled_score'][:16],"原始dot与独立C的scale不一致"
        expected[15][272:288]=raw
    actual=[]
    for line in (folder/'run/out/mha_final_memory.txt').read_text().splitlines():
        v=line.split()[2];actual.append(None if re.search('[xz]',v,re.I) else int(v,16))
    flat=[v for row in expected for v in row]
    aa=[r[0] for r in tr['T'] if r[1]==1];period=budget['projection_period']
    writes=tr['W'];qkv=[r for r in writes if r[1] in (12,13,14)]
    dots=[r for r in writes if r[1]==15 and 272<=r[2]<288]
    done=[r for r in writes if r[1]==15 and r[2]==519]
    expected_writes=[]
    for j in range(32):
        a=512*(j//16)+112+j%16
        expected_writes.extend([(14,j,ref['q'][j]),(12,a,ref['k_cache'][a]),(13,a,ref['v_cache'][a])])
    expected_writes.extend((15,272+i,v) for i,v in enumerate(raw));expected_writes.append((15,519,1))
    ports={p:[r for r in tr['D'] if r[1]==p and r[3]==1] for p in range(74)}
    gates={'all_RAM':actual==flat,'A192':len(aa)==192,
           'A_calendar':aa==[budget['expected_first_A']+period*i for i in range(192)],
           'B768':sum(r[2]==1 for r in tr['T'])==768,
           'all_write_addresses_values':Counter((r[1],r[2],r[3]) for r in writes)==Counter(expected_writes),
           'qkv_writes96':len(qkv)==96,'raw_dot_values':[r[3] for r in dots]==raw,
           'unique_done':len(done)==1 and done[0][3]==1,
           'final_FIFO_quiet':all(v==0 for v in tr['F'][-1][1:]),
           'known':tr['END'][-1][1]==0,
           'W_requests768':[r[2] for r in ports[38]]==[0x0c03c000+i for i in range(768)],
           'x_requests192':[r[2] for r in ports[26]]==[0x0c003c00+k for _ in range(24) for k in range(8)]}
    for lane in range(4):
        gates[f'A_values{lane}']=[r[2] for r in ports[16+lane]]==[ref['x'][4*k+lane] for _ in range(24) for k in range(8)]
        weights=[];transport=[];prefix=[]
        for group in range(24):
            w=ref[['wq','wk','wv'][group//8]];j=4*(group%8)+lane;acc=0
            weights.extend(w[(4*k+lane)*32+4*(group%8)+c] for k in range(8) for c in range(4))
            for k in range(8):
                partial=sum(ref['x'][4*k+r]*w[(4*k+r)*32+j] for r in range(4))&MASK
                transport.extend([partial,partial]);acc=(acc+partial)&MASK;prefix.append(acc)
        gates[f'B_values{lane}']=[r[2] for r in ports[20+lane]]==weights
        gates[f'raw_transport{lane}']=[r[2] for r in ports[8+2*lane]]==transport
        selected=[r for r in tr['NI'] if r[1]==4+lane and r[3]==0 and r[7]==0 and r[14]==1]
        states={r[0]:r[2] for r in tr['N'] if r[1]==4+lane}
        gates[f'accumulation_prefix{lane}']=[states[r[0]] for r in selected]==prefix
    if include_qkt:
        eq=[ref['q'][16*h+d] for h in range(2) for _ in range(8) for d in range(16)]
        ek=[ref['k_cache'][512*h+16*n+d] for h in range(2) for n in range(8) for d in range(16)]
        gates['QK_rx256']=[r[2] for r in ports[0]]==eq and [r[2] for r in ports[1]]==ek
        gates['QK_reads256_each']=sum(r[1]==14 for r in tr['R'])==256 and sum(r[1]==12 for r in tr['R'])==256
        accepted=[];ap=[];ep=[];state={r[0]:r[14] for r in tr['H'] if r[1]==0}
        if len(ports[0])==256:
            for h in range(2):
                first,last=ports[0][128*h][0]+7,ports[0][128*h+127][0]+7
                rows=[r for r in tr['G'] if first<=r[0]<=last and r[17]==2 and r[6]==r[8]==r[18]==1]
                accepted.extend((r[5],r[7]) for r in rows);ap.extend(state[r[0]] for r in rows)
                acc=0
                for i in range(128*h,128*h+128):acc=(acc+eq[i]*ek[i])&MASK;ep.append(acc)
        gates['QK_MAC256_operands']=accepted==list(zip(eq,ek));gates['QK_MAC256_prefix']=ap==ep
    if done:
        t=done[0][0]
        gates['quiet_after_done']=all(r[0]<=t for r in tr['R']+writes) and all(all(v==0 for v in r[1:]) for r in tr['F'] if r[0]>=t+8)
    report={'result':'PASS' if all(gates.values()) else 'FAIL','scope':'single UPT QKV/cache'+('/raw QK' if include_qkt else ''),
            'mode':budget['mode'],'scenario':folder.name.split('-')[-1],'gates':gates,
            'projection_period':period,'first_A':aa[0] if aa else None,'last_A':aa[-1] if aa else None,
            'qkv_last_write':max((r[0] for r in qkv),default=None),
            'dot_write_cycles':[r[0] for r in dots],'raw_dot':raw,
            'last_business_write':max((r[0] for r in qkv+dots),default=None),'done':done[0][0] if done else None,
            'first_difference':next(((i,x,y) for i,(x,y) in enumerate(zip(actual,flat)) if x!=y),None),
            'budget':budget,'model':str(MODEL),'model_sha256':sha(MODEL),'hardware_verified':False}
    write(folder/'report.json',json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return int(not all(gates.values()))

def check_post(folder,banks,ref,budget):
    tr=parse_trace(folder);expected=[row.copy() for row in banks]
    for i,v in enumerate(ref['score_work']):expected[i%4][64+i//4]=v
    for i,v in enumerate(ref['normalized_score']):expected[i%4][16+i//4]=v
    expected[15][260:264]=ref['sum']
    for i,v in enumerate(ref['attn_out']):expected[8+i%4][32+i//4]=v
    for h in range(2):expected[15][517+h]=33
    expected[15][519]=1
    flat=[v for row in expected for v in row];actual=[]
    for line in (folder/'run/out/mha_final_memory.txt').read_text().splitlines():
        v=line.split()[2];actual.append(None if re.search('[xz]',v,re.I) else int(v,16))
    g={'all_RAM':actual==flat,'writes69':len(tr['W'])==69,'quiet':all(v==0 for v in tr['F'][-1][1:]),'known':tr['END'][-1][1]==0}
    active=sum(any(ref['normalized_score'][8*h:8*h+8]) for h in range(2))
    g['V_reads16_per_active_head']=sum(r[1]==13 for r in tr['R'])==16*active
    report={'result':'PASS' if all(g.values()) else 'FAIL','mode':'post','gates':g,'writes':tr['W'],
      'first_difference':next(((i,x,y) for i,(x,y) in enumerate(zip(actual,flat)) if x!=y),None),'budget':budget,
      'model':str(MODEL),'model_sha256':sha(MODEL)}
    write(folder/'report.json',json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return int(not all(g.values()))

def public_memory(banks,ref):
    expected=[row.copy() for row in banks]
    expected[12]=ref['k_cache'].copy();expected[13]=ref['v_cache'].copy();expected[14][:32]=ref['q']
    expected[15][:128]=ref['scaled_score'];expected[15][256:260]=ref['max_score'];expected[15][260:264]=ref['sum']
    for i,v in enumerate(ref['score_work']):expected[i%4][64+i//4]=v
    for i,v in enumerate(ref['normalized_score']):expected[i%4][16+i//4]=v
    for i,v in enumerate(ref['attn_out']):expected[8+i%4][32+i//4]=v
    for i,v in enumerate(ref['y']):expected[8+i%4][48+i//4]=v
    expected[15][512:520]=[8]*4+[18,33,33,1]
    return expected

def regression_statistics(report, tr, ref, actual):
    """公共回归只判业务结果和必要写回协议；内部观测保留为调试诊断。"""
    addresses = [(8+j%4, 48+j//4) for j in range(len(ref["y"]))]
    expected = dict(zip(addresses, ref["y"]))
    outputs = [r for r in tr["W"] if (r[1], r[2]) in expected]
    counts = Counter((r[1], r[2]) for r in outputs)
    required = Counter(addresses)
    extra = sum((counts-required).values())
    missing = sum((required-counts).values())
    values = defaultdict(list)
    for cycle, bank, address, value in outputs:
        values[bank, address].append(value)
    matched = sum(bool(values[p]) and values[p][0] == expected[p] for p in addresses)
    mismatched = sum(bool(values[p]) and values[p][0] != expected[p] for p in addresses)
    checks = {
        "model_completed": bool(tr["END"]) and tr["END"][-1][1] == 0,
        "write_protocol": report["gates"]["public_route_and_pairing"] is True,
        "final_y_addresses_and_count": bool(addresses) and not extra and not missing,
        "final_y_values": matched == len(addresses) and not mismatched,
    }
    for name in ("k_cache", "v_cache"):
        bank = 12 if name == "k_cache" else 13
        checks[name] = len(ref[name]) == 1024 and actual[bank*1024:(bank+1)*1024] == ref[name]
    passed = all(checks.values())
    report["regression_gates"] = checks
    debug = report["gates"]
    report["debug_acceptance_status"] = (
        "FAIL" if any(value is False for value in debug.values())
        else "INCOMPLETE" if any(value is None for value in debug.values()) else "PASS")
    report["result"] = report["acceptance_status"] = "PASS" if passed else "FAIL"
    report["summary"] = {"bit_match": matched, "bit_mismatch": mismatched,
                         "extra_beats": extra, "missing_beats": missing,
                         "RESULT": report["result"]}
    cycles = [r[0] for r in outputs]
    end = max(cycles) if passed and cycles else None
    report["performance"] = {
        "upu_count": 8, "input_num": len(ref["x"]),
        "net_throughput": (max(cycles)-min(cycles))/(len(cycles)-1)
        if passed and len(cycles)>1 else None,
        "net_unit": "cyc/result", "e2e_start_cycle": 0, "e2e_end_cycle": end,
        "e2e_delay": end, "e2e_throughput": end/len(ref["x"]) if end is not None else None,
        "e2e_unit": "cyc/input", "scope": "public_clock0_to_last_y_write_request",
    }


def full_statistics(report,tr,ref,actual):
    """原始x为工作量，最终y写流为net；业务完成沿用模型时钟原点口径。"""
    if report.get("validation_profile") == "regression":
        regression_statistics(report, tr, ref, actual)
        return
    addresses=[(8+j%4,48+j//4) for j in range(len(ref['y']))]
    address_set=set(addresses)
    outputs=[r for r in tr['W'] if (r[1],r[2]) in address_set]
    counts=Counter((r[1],r[2]) for r in outputs);required=Counter(addresses)
    matched=sum(b*1024+a<len(actual) and actual[b*1024+a]==value
                for (b,a),value in zip(addresses,ref['y']))
    cycles=[r[0] for r in outputs]
    extra=sum((counts-required).values());missing=sum((required-counts).values())
    passed=(report['result']=='PASS' and all(report['gates'].values())
            and matched==len(addresses) and not extra and not missing)
    end=(report.get('effective') if report.get('effective') is not None
         else max(cycles) if cycles else None) if passed else None
    report['summary']={
        'bit_match':matched,'bit_mismatch':len(addresses)-matched,
        'extra_beats':extra,'missing_beats':missing,'RESULT':'PASS' if passed else 'FAIL'}
    report['performance']={
        'upu_count':8,'input_num':len(ref['x']),
        'net_throughput':(max(cycles)-min(cycles))/(len(cycles)-1)
        if passed and len(cycles)>1 else None,
        'net_unit':'cyc/result','e2e_start_cycle':0,'e2e_end_cycle':end,
        'e2e_delay':end,'e2e_throughput':end/len(ref['x']) if end is not None else None,
        'e2e_unit':'cyc/input'}


def print_regression_report(folder, report, *, replay=False):
    performance, summary = report["performance"], report["summary"]
    print("ah33_mha_decode：冻结整数MHA Decode，单UPT业务回归")
    print(f"root           : {folder}")
    print("运行方式       : 存档重放，保留原运行身份，未重新仿真" if replay
          else "运行方式       : 公共.vrl产物的业务回归检查，不另起仿真")
    print("reference      : 独立整数C；最终y和KV缓存结果、地址/数量/写回配对")
    failed = [name for name, value in report["regression_gates"].items() if not value]
    if failed:
        print("ERROR: 业务回归检查失败：" + ", ".join(failed))
    debug_failed = [name for name, value in report["gates"].items() if value is False]
    unobserved = report.get("unobserved_checks", [])
    print(f"调试诊断       : 未观测{len(unobserved)}项、已观测失败{len(debug_failed)}项；保留报告明细，不作为回归门槛")
    print("\n=== PERFORMANCE (Heavy / UPT0) ===")
    print(f"upu count      : {performance['upu_count']}")
    print("核型与分工     : 4 Heavy + 4 Native；另有1 TPU，不计入UPU数量")
    print(f"input num      : {performance['input_num']} (原始x，1 token × 32元素)")
    net = performance["net_throughput"]
    print(f"net throughput : {net:.4g} cyc/result (最终y写请求平均间隔)" if net is not None
          else "net throughput : N/A")
    end, delay = performance["e2e_end_cycle"], performance["e2e_delay"]
    print("e2e start      : 0 (公共模型时钟原点)")
    print(f"e2e end        : {end if end is not None else 'N/A'} (末次y业务写请求，公共cyc)")
    print(f"e2e delay      : {str(delay)+' cycles' if delay is not None else 'N/A'}")
    throughput = performance["e2e_throughput"]
    print(f"e2e throughput : {throughput:.4g} cyc/input (e2e delay / input num)" if throughput is not None
          else "e2e throughput : N/A")
    print("\n=== SUMMARY ===")
    for field in ("bit_match", "bit_mismatch", "extra_beats", "missing_beats", "RESULT"):
        print(f"{field:14}: {summary[field]}")


def print_full_report(folder,report,*,replay=False):
    if report.get("validation_profile") == "regression":
        print_regression_report(folder, report, replay=replay)
        return
    performance,summary=report['performance'],report['summary']
    print('ah33_mha_decode：冻结整数MHA Decode，单UPT完整检查')
    print(f'root           : {folder}')
    print('运行方式       : 存档重放，保留原运行身份，未重新仿真' if replay else
          '运行方式       : 公共.vrl产物检查，不另起仿真' if report.get('entry')=='public_vrl'
          else '运行方式       : 本次独立软件模型运行')
    print('reference      : 独立整数C；bitmatch统计最终y写请求，原完整验收保留'
          if report.get('entry')=='public_vrl' else
          'reference      : 独立整数C；bitmatch统计最终y，原完整检查项全部保留')
    failed=[name for name,value in report['gates'].items() if value is False]
    unobserved=report.get('unobserved_checks',[])
    print(f"完整检查项     : {len(report['gates'])-len(failed)-len(unobserved)}/{len(report['gates'])}")
    if unobserved:
        print(f"未观测检查项   : {len(unobserved)}，原验收保留；完整验收未完成")
        print('公共请求比较   : '+report['request_result'])
        print('最终y写口周期  : '+str(report['request_last_y_port'])+'（公共日志原始cyc，非RAM内部采样）')
    if failed:
        print('ERROR: full-chain validation failed')
        print('失败检查项     : '+', '.join(failed[:8]))
    elif summary['RESULT']=='FAIL' and not unobserved:
        print('ERROR: final y validation failed')
    print('\n=== PERFORMANCE (Heavy / UPT0) ===')
    print(f"upu count      : {performance['upu_count']}")
    print('核型与分工     : 4 Heavy + 4 Native；另有1 TPU，不计入UPU数量')
    print(f"input num      : {performance['input_num']} (原始x，1 token × 32元素)")
    net=performance['net_throughput']
    print(f'net throughput : {net:.4g} cyc/result (最终y业务写回平均间隔)'
          if net is not None else 'net throughput : N/A')
    end,delay=performance['e2e_end_cycle'],performance['e2e_delay']
    print('e2e start      : 0 (模型时钟原点，沿用业务可见周期口径)')
    print(f"e2e end        : {end if end is not None else 'N/A'} (最后y业务写回)")
    print(f"e2e delay      : {str(delay)+' cycles' if delay is not None else 'N/A'}")
    throughput=performance['e2e_throughput']
    print(f'e2e throughput : {throughput:.4g} cyc/input (e2e delay / input num)'
          if throughput is not None else 'e2e throughput : N/A')
    print('\n=== SUMMARY ===')
    for field in ('bit_match','bit_mismatch','extra_beats','missing_beats','RESULT'):
        print(f'{field:14}: {summary[field]}')


def replay_program(source):
    """旧存档比较保留计算程序，只忽略本轮增加的主机输入装载块。"""
    source = re.sub(rb"(?ms)^    // BEGIN DELIVERED_INPUTS\n.*?^    // END DELIVERED_INPUTS\n",
                    b"", source)
    source = source.replace("//     2026-11-11 / ym+gpt-6-astra：装配加载交付原始输入；生成器仅由开发阶段显式调用。\n".encode("utf-8"), b"")
    marker = b"// UASM_PREPARE: app/aihot/ah33_mha_decode/ah33_mha_decode_check.py\n"
    return source.replace(marker, b"")


def replay_full(folder):
    """只读重排源存档的完整验收成绩，保留其原检查合同与运行身份。"""
    folder=folder.expanduser().resolve()
    report=json.loads((folder/'report.json').read_text())
    ref=json.loads((folder/'reference.json').read_text())
    if (replay_program((folder/'program.v').read_bytes())!=replay_program((HERE/CASE_V).read_bytes())
            or len(ref['x'])!=32 or len(ref['y'])!=32
            or report.get('mode') not in ('full','full_pipeline')):
        raise ValueError('存档的程序或规模与当前Decode正式入口不符')
    if report.get('entry')=='public_vrl':
        print_full_report(folder,report,replay=True)
        return int(report['summary']['RESULT']!='PASS')
    actual=[]
    for line in (folder/'run/out/mha_final_memory.txt').read_text().splitlines():
        word=line.split()[2]
        actual.append(None if re.search('[xz]',word,re.I) else int(word,16))
    full_statistics(report,parse_trace(folder),ref,actual)
    print_full_report(folder,report,replay=True)
    return int(report['summary']['RESULT']!='PASS')


def check_full(folder,banks,ref,budget,output_name='report.json',*,tr=None,actual=None,public=None):
    parameters=budget.get('formal_parameters') or formal_program()[1]['formal_parameters']
    period=parameters['AH33_PROJECTION_PERIOD']
    monitor=parameters['AH33_MONITOR_START']
    post_end=parameters['AH33_WO_FIRST_A']
    if tr is None:tr=parse_trace(folder)
    expected=public_memory(banks,ref);flat=[v for row in expected for v in row]
    if actual is None:
        actual=[]
        for line in (folder/'run/out/mha_final_memory.txt').read_text().splitlines():
            v=line.split()[2];actual.append(None if re.search('[xz]',v,re.I) else int(v,16))
    writes=tr['W'];controls=[r for r in writes if r[1]==15 and 512<=r[2]<520]
    business=[r for r in writes if r not in controls]
    aa=[r[0] for r in tr['T'] if r[1]==1];qkv=aa[:192];wo=aa[192:]
    g={'all_RAM':actual==flat,'business_writes212':len(business)==212,'control_writes12':len(controls)==12,
       'QKV_A192':len(qkv)==192,'QKV_II6':[b-a for a,b in zip(qkv,qkv[1:])]==[period]*191,
       'Wo_A64':len(wo)==64,'Wo_II6':[b-a for a,b in zip(wo,wo[1:])]==[period]*63,
       'B1024':sum(r[2]==1 for r in tr['T'])==1024,'known':tr['END'][-1][1]==0,
       'final_FIFO_quiet':bool(tr['F']) and all(v==0 for v in tr['F'][-1][1:])}
    done=[r for r in controls if r[2]==519]
    g['unique_done']=len(done)==1
    done_cycle=done[0][0] if done else None
    if done_cycle is not None:
        g['quiet_tail']=all(r[0]<=done_cycle for r in tr['R']+tr['W']) and all(all(v==0 for v in r[1:]) for r in tr['F'] if r[0]>=done_cycle+8)
    ywrite=[r for r in business if 8<=r[1]<12 and 48<=r[2]<56]
    score=[r for r in business if r[1]==15 and r[2]<16]
    maximum=[r for r in business if r[1]==15 and r[2] in (256,257)]
    control_reads=[r for r in tr['R'] if r[1]==15 and 512<=r[2]<519]
    g['control_reads11']=len(control_reads)==11
    g['QK_values']=[r[3] for r in score]==ref['scaled_score'][:16]
    g['max_values']=[r[3] for r in maximum]==ref['max_score'][:2]
    max_state={r[0]:r[11] for r in tr['H'] if r[1]==1}
    max_prefix=[max(ref['scaled_score'][8*h:8*h+n+1]) for h in range(2) for n in range(8)]
    # 正式程序由Heavy1.G0归约；每16拍的score在第12拍核对已更新的r1。
    g['max16_prefix']=[max_state.get(r[0]+12) for r in score]==max_prefix
    g['G4_no_mul_div']=not any(tr[k] for k in ('GM','GD','FM','FD'))
    g['workers_stopped']=len({tuple(r[1:11]) for r in tr['P'][-8:]})==1
    g['TPU_drained']=all(all(r[i]==0 for i in (1,2,3,4,8)) for r in tr['T'][-8:])
    expected_writes=[]
    for j in range(32):
        expected_writes.extend([(14,j,ref['q'][j]),(12,512*(j//16)+112+j%16,ref['k_cache'][512*(j//16)+112+j%16]),
          (13,512*(j//16)+112+j%16,ref['v_cache'][512*(j//16)+112+j%16]),
          (8+j%4,32+j//4,ref['attn_out'][j]),(8+j%4,48+j//4,ref['y'][j])])
    for i in range(16):expected_writes.extend([(15,i,ref['scaled_score'][i]),(i%4,64+i//4,ref['score_work'][i]),(i%4,16+i//4,ref['normalized_score'][i])])
    for h in range(2):expected_writes.extend([(15,256+h,ref['max_score'][h]),(15,260+h,ref['sum'][h])])
    g['all_business_addresses_values']=Counter((r[1],r[2],r[3]) for r in business)==Counter(expected_writes)
    ports={p:[r for r in tr['D'] if r[1]==p and (r[3]==1 or public is not None and r[3] is None)] for p in range(74)}
    g['W_requests1024']=[r[2] for r in ports[38]]==[0x0c03c000+i for i in range(1024)]
    g['x_A_requests256']=[r[2] for r in ports[26]]==[0x0c003c00+k for _ in range(24) for k in range(8)]+[0x0c3c0020+k for _ in range(8) for k in range(8)]
    g['q_requests256']=[r[2] for r in ports[68]]==[(1<<24)+16*h+i for h in range(2) for _ in range(8) for i in range(16)]
    g['K_requests256']=[r[2] for r in ports[62]]==[(1<<22)+512*h+i for h in range(2) for i in range(128)]
    g['control_read_values']=[r[2] for r in ports[0] if r[0]>=monitor]==[24]*4+[18,33,33]+[8]*4
    bprime=[r for r in tr['T'] if r[2]==1 and r[0]>=parameters['AH33_WO_TPU_PREFILL']][:4]
    g['Wo_B_prefill4']=[(r[0],r[7]) for r in bprime]==[(parameters['AH33_WO_TPU_PREFILL']+25+i,i) for i in range(4)]
    active=[any(ref['normalized_score'][8*h:8*h+8]) for h in range(2)]
    g['physical_read_count']=len(tr['R'])==5677+16*sum(active)
    v_requests=[r[2] for r in ports[65] if r[2]&(1<<23)]
    expected_v=[]
    expected_reader=[]
    for h in range(2):
        expected_reader.extend([(1<<25)+256+h,*[(1<<25)+8*h+i for i in range(8)],
          *[(1<<(10+i%4))+64+2*h+i//4 for i in range(8)]])
        if active[h]:
            selected=ref['normalized_score'][8*h:8*h+8].index(1)
            row=[(1<<23)+512*h+16*selected+i for i in range(16)]
            expected_v.extend(row);expected_reader.extend(row)
    g['selected_V_and_zero_head_no_read']=v_requests==expected_v
    g['reader_all_addresses']=[r[2] for r in ports[65]]==expected_reader
    # The independent C supplies the mathematical operands and prefixes.
    expected_q=[ref['q'][16*h+d] for h in range(2) for _ in range(8) for d in range(16)]
    expected_k=[ref['k_cache'][512*h+16*n+d] for h in range(2) for n in range(8) for d in range(16)]
    q_inputs=[r for r in ports[0] if r[0]<monitor]
    k_inputs=[r for r in ports[1] if r[0]<monitor]
    g['QK_rx_pairs']=[r[2] for r in q_inputs]==expected_q and [r[2] for r in k_inputs]==expected_k
    g['G3_MAC256_operands']=g['G3_MAC256_prefix']=False
    if len(q_inputs)==256:
        hh={r[0]:r[14] for r in tr['H'] if r[1]==0};accepted=[];actual_prefix=[];expected_prefix=[]
        for h in range(2):
            first,last=q_inputs[128*h][0]+7,q_inputs[128*h+127][0]+7
            rows=[r for r in tr['G'] if first<=r[0]<=last and r[17]==2 and r[6]==r[8]==r[18]==1]
            accepted.extend((r[5],r[7]) for r in rows);actual_prefix.extend(hh[r[0]] for r in rows)
            acc=0
            for i in range(128*h,128*h+128):acc=(acc+expected_q[i]*expected_k[i])&MASK;expected_prefix.append(acc)
        g['G3_MAC256_operands']=accepted==list(zip(expected_q,expected_k))
        g['G3_MAC256_prefix']=actual_prefix==expected_prefix
    for lane in range(4):
        expected_a=[ref['x'][4*k+lane] for _ in range(24) for k in range(8)]
        expected_a.extend(ref['attn_out'][4*k+lane] for _ in range(8) for k in range(8))
        expected_b=[]
        for gg in range(32):
            matrix=ref[['wq','wk','wv','wo'][gg//8]]
            expected_b.extend(matrix[(4*k+lane)*32+4*(gg%8)+r] for k in range(8) for r in range(4))
        g[f'TPU_A_values_lane{lane}']=[r[2] for r in ports[16+lane]]==expected_a
        g[f'TPU_B_values_lane{lane}']=[r[2] for r in ports[20+lane]]==expected_b
        for part in ('QKV','Wo'):
            raw=[];prefix=[]
            for gg in range(24 if part=='QKV' else 8):
                acc=0
                for k in range(8):
                    j=4*(gg%8)+lane
                    if part=='QKV':
                        matrix=ref[['wq','wk','wv'][gg//8]]
                        value=sum(ref['x'][4*k+r]*matrix[(4*k+r)*32+j] for r in range(4))&MASK
                    else:value=sum(ref['attn_out'][4*k+r]*ref['wo'][(4*k+r)*32+j] for r in range(4))&MASK
                    raw.extend([value,value]);acc=(acc+value)&MASK;prefix.append(acc)
            low,high=(0,monitor) if part=='QKV' else (wo[0] if wo else post_end,3000)
            g[f'{part}_raw_lane{lane}']=[r[2] for r in ports[8+2*lane] if low<=r[0]<high]==raw
            selected=[r for r in tr['NI'] if r[1]==4+lane and low<=r[0]<high and r[3]==0 and r[7]==0 and r[14]==1]
            states={r[0]:r[2] for r in tr['N'] if r[1]==4+lane}
            g[f'{part}_prefix_lane{lane}']=[states[r[0]] for r in selected]==prefix
        for p0,p1 in [(48+3*lane,49+3*lane)]:
            if wo or public is not None:
                first=wo[0] if wo else parameters['AH33_WO_FIRST_A']
                g[f'Wo_paired_lane{lane}']=[r[0] for r in ports[p0] if r[0]>=first]==[r[0] for r in ports[p1] if r[0]>=first]
    expected_delta=ref['score_work'][:16];expected_sum=[]
    for h in range(2):
        acc=0
        for v in expected_delta[8*h:8*h+8]:acc=(acc+v)&MASK;expected_sum.append(acc)
    deltas=[r[13] for r in tr['NI'] if r[1]==5 and monitor<=r[0]<post_end and r[3]==2 and r[7]==1 and r[14]==1]
    sums=[r[13] for r in tr['NI'] if r[1]==5 and monitor<=r[0]<post_end and r[3]==3 and r[7]==0 and r[14]==1]
    g['delta16_values']=deltas==expected_delta;g['sum16_prefix']=sums==expected_sum
    eq=[r for r in tr['NI'] if r[1]==5 and monitor<=r[0]<post_end and r[7]==2 and r[14]==1]
    g['EQU16_operands']=[(r[17],r[18]) for r in eq]==[(ref['score_work'][i],ref['sum'][i//8]) for i in range(16)]
    g['EQU16_results']=[r[13] for r in eq]==ref['normalized_score'][:16]
    ycommits=[r for r in tr['M'] if 8<=r[1]<12]
    g['y32_committed']=Counter((r[1],r[2],r[3]) for r in ycommits)==Counter((8+j%4,48+j//4,ref['y'][j]) for j in range(32))
    g['all_ports_ready']=all(r[3]==1 for r in tr['D'])
    done_commits=[r for r in tr['M'] if r[1]==15 and r[2]==519]
    # 保留正式六拍版本原验收中的分发、控制、PV掩码及性能边界。
    expected_controls=[(15,512+i,value) for value in (24,8) for i in range(4)]
    expected_controls += [(15,516,18),(15,517,33),(15,518,33),(15,519,1)]
    g['control12_addresses_values']=Counter(tuple(r[1:4]) for r in controls)==Counter(expected_controls)
    max_inputs=[r for r in ports[2] if r[0]<monitor]
    g['max16_inputs']=[r[2] for r in max_inputs]==ref['scaled_score'][:16]
    g['score_fanout_cycles']=[r[0] for r in max_inputs]==[r[0] for r in score]
    first_score=parameters['AH33_MAX_FIRST_SCORE']
    g['max_write_cycles']=[r[0] for r in maximum]==[first_score+137,first_score+330]
    qkv_writes=[r for r in business if r[1] in (12,13,14)]
    v_writes=[r for r in business if r[1]==13]
    g['max_finished_during_V']=bool(maximum and v_writes) and max(r[0] for r in maximum)<max(r[0] for r in v_writes)
    score_reads=[r for r in tr['R'] if r[1]==15 and 0<=r[2]<16]
    g['no_max_score_rereads']=([r[2] for r in score_reads]==list(range(16))
                               and all(r[0]>=monitor for r in score_reads))
    masks=[r[13] for r in tr['NI'] if r[1]==5 and monitor<=r[0]<post_end and r[7]==8 and r[14]==1]
    g['PV_mask32_values']=masks==ref['attn_out']
    a_writes=[r for r in business if 8<=r[1]<12 and 32<=r[2]<40]
    a_reads=[r for r in tr['R'] if 8<=r[1]<12 and 32<=r[2]<40]
    last_a=max((r[0] for r in a_writes),default=None)
    g['QKV_performance_preserved']=bool(qkv_writes) and max(r[0] for r in qkv_writes)<=1257
    g['QK_overlap_V']=bool(score and v_writes) and min(r[0] for r in score)<max(r[0] for r in v_writes)
    g['Wo_reads_after_A_ready']=last_a is not None and bool(a_reads) and min(r[0] for r in a_reads)>last_a
    g['PV_last_write_preserved']=last_a is not None and last_a<=parameters['AH33_WO_FIRST_A']-3
    g['Wo_first_A']=bool(wo) and wo[0]==parameters['AH33_WO_FIRST_A']
    g['Wo_B_prefill_overlaps_PV']=bool(bprime) and last_a is not None and bprime[0][0]<last_a
    last_y=max((r[0] for r in ycommits),default=None)
    final_done=done_commits[0][0] if done_commits else done_cycle
    g['full_performance_preserved']=(last_y is not None and final_done is not None
        and last_y<=parameters['AH33_WO_FIRST_A']+63*period+18
        and final_done<=parameters['AH33_DONE_ROUTE_START']+9)
    if public is not None:
        # 原 RAM/FIFO/运算寄存器检查仍保留。历史 VPI 的绝对采样编号也不直接套用到公共 TB。
        unavailable=('all_RAM','QKV_A192','QKV_II6','Wo_A64','Wo_II6','B1024','known',
          'final_FIFO_quiet','quiet_tail','max16_prefix','G4_no_mul_div','TPU_drained',
          'Wo_B_prefill4','G3_MAC256_operands','G3_MAC256_prefix','delta16_values','sum16_prefix',
          'EQU16_operands','EQU16_results','y32_committed','all_ports_ready','PV_mask32_values',
          'Wo_first_A','Wo_B_prefill_overlaps_PV','full_performance_preserved','physical_read_count',
          'max_write_cycles')
        unavailable+=tuple(f'{part}_prefix_lane{lane}' for part in ('QKV','Wo') for lane in range(4))
        for name in unavailable:g[name]=None
        g['public_route_and_pairing']=not public['observation']['errors']
        g['request_memory_image']=actual==flat
        g['request_quiet_after_done']=done_cycle is not None and all(r[0]<=done_cycle for r in tr['R']+tr['W'])
    report={'result':'PASS' if all(g.values()) else 'FAIL','mode':'full','gates':g,
      'first_difference':next(((i,x,y) for i,(x,y) in enumerate(zip(actual,flat)) if x!=y),None),
      'effective':max((r[0] for r in ycommits),default=None),'done':done_commits[0][0] if done_commits else done_cycle,
      'last_business_port':max((r[0] for r in business),default=None),'done_port':done_cycle,'end':tr['END'][-1][0],
      'QKV_A':[qkv[0],qkv[-1]] if qkv else [],'Wo_A':[wo[0],wo[-1]] if wo else [],
      'score_cycles':[r[0] for r in score],'max_cycles':[r[0] for r in maximum],
      'control_writes':controls,'control_reads':control_reads,'y_writes':ywrite,'business_count':len(business),
      'budget':budget,'model':public['model'] if public else str(MODEL),
      'model_sha256':public['model_sha256'] if public else sha(MODEL),'hardware_verified':False}
    if public is not None:
        report['entry']='public_vrl';report['observation']=public['observation']
        report['validation_profile']='regression'
        report['unobserved_checks']=[name for name,value in g.items() if value is None]
        report['request_result']='PASS' if all(value for value in g.values() if value is not None) else 'FAIL'
        report['acceptance_status']='INCOMPLETE' if report['request_result']=='PASS' else 'FAIL'
        report['request_last_y_port']=max((r[0] for r in ywrite),default=None)
        report['request_y_mean_interval']=(max(r[0] for r in ywrite)-min(r[0] for r in ywrite))/(len(ywrite)-1) if len(ywrite)>1 else None
        report['request_memory_difference']=report.pop('first_difference')
    full_statistics(report,tr,ref,actual)
    write(folder/output_name,json.dumps(report,indent=2)+'\n')
    print_full_report(folder,report)
    return int(report['summary']['RESULT']!='PASS')
def check_wo(folder,banks,ref,budget):
    tr=parse_trace(folder);g={};detail={}
    def equal(k,a,b):
        g[k]=a==b
        if a!=b:
            detail[k]={"expected_count":len(b) if isinstance(b,list) else None,"actual_count":len(a) if isinstance(a,list) else None,
                       "first":next(({"index":i,"actual":x,"expected":y} for i,(x,y) in enumerate(zip(a,b)) if x!=y),None) if isinstance(a,list) and isinstance(b,list) else [a,b]}
    ports={p:[(row[0],row[2]) for row in tr["D"] if row[1]==p and row[3]==1] for p in range(74)}
    a=[row[0] for row in tr["T"] if row[1]==1];bcap=[row[0] for row in tr["T"] if row[2]==1]
    equal("A_count",len(a),64);equal("B_count",len(bcap),256)
    equal("A_intervals",[y-x for x,y in zip(a,a[1:])],[7]*63)
    actual_mem=[[None]*1024 for _ in range(16)]
    for line in (folder/"run/out/mha_final_memory.txt").read_text().splitlines():
        bb,aa,v=line.split();actual_mem[int(bb)][int(aa)]=None if re.search("[xz]",v,re.I) else int(v,16)
    expected=[row.copy() for row in banks]
    for j in range(32):expected[8+j%4][48+j//4]=ref["y"][j]
    expected[15][519]=1
    equal("full_RAM",[v for row in actual_mem for v in row],[v for row in expected for v in row])
    business=[row for row in tr["W"] if not(row[1]==15 and row[2]==519)]
    expected_writes=[(8+l,48+gg,ref["y"][4*gg+l]) for gg in range(8) for l in range(4)]
    equal("physical_writes",[(r[1],r[2],r[3]) for r in business],expected_writes)
    equal("W_requests",[v for _,v in ports[38]],[0x0c03c300+i for i in range(256)])
    equal("A_requests",[v for _,v in ports[26]],[0x0c3c0020+k for gg in range(8) for k in range(8)])
    for l in range(4):
        equal(f"desc{l}",[v for _,v in ports[9+2*l]],list(range(48,56)))
        partial=[];prefix=[];acc=0
        for gg in range(8):
            acc=0
            for k in range(8):
                value=sum(ref["attn_out"][4*k+r]*ref["wo"][(4*k+r)*32+4*gg+l] for r in range(4))&MASK
                partial.extend([value,value]);acc=(acc+value)&MASK;prefix.append(acc)
        equal(f"raw_partial{l}",[v for _,v in ports[8+2*l]],partial)
        selected=[row for row in tr["NI"] if row[1]==4+l and row[3]==0 and row[7]==0 and row[14]==1]
        state={row[0]:row[2:] for row in tr["N"] if row[1]==4+l}
        equal(f"prefix{l}",[state[row[0]][0] for row in selected],prefix)
        equal(f"y_pair{l}",[t for t,_ in ports[48+3*l]],[t for t,_ in ports[49+3*l]])
        equal(f"y_values{l}",[v for _,v in ports[49+3*l]],[ref["y"][4*gg+l] for gg in range(8)])
    end=tr["END"][-1][0]
    equal("observer_known",tr["END"][-1][1],0)
    done=[r for r in tr["W"] if r[1]==15 and r[2]==519]
    equal("unique_done",len(done),1)
    done_cyc=done[0][0] if len(done)==1 else end
    equal("FIFO_quiet",all(all(v==0 for v in row[1:]) for row in tr["F"] if row[0]>=done_cyc+8),True)
    equal("UDM_quiet",all(r[0]<=done_cyc for r in tr["W"]+tr["R"]),True)
    equal("port_acceptance",all(r[3]==1 for r in tr["D"]),True)
    ylast=max((t for l in range(4) for t,_ in ports[49+3*l]),default=None)
    report={"result":"PASS" if all(g.values()) else "FAIL","mode":"wo","gates":g,"errors":detail,
            "first_A":a[0] if a else None,"last_A":a[-1] if a else None,"A_intervals":Counter(y-x for x,y in zip(a,a[1:])),
            "last_y_port":ylast,"effective":ylast+2 if ylast is not None else None,"done":done_cyc,"end":end,
            "hardware_verified":False,"model":str(MODEL),"model_sha256":sha(MODEL),"budget":budget}
    write(folder/"report.json",json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ["result","first_A","last_A","last_y_port","effective","done"]}),flush=True)
    print("失败项:",[k for k,v in g.items() if not v],flush=True)
    return 0 if report["result"]=="PASS" else 1
def formal_program():
    """读取正式汇编的公开参数和镜像长度，不生成或改写程序。"""
    parameters={
        'AH33_D_MODEL':32,'AH33_NUM_HEADS':2,'AH33_HEAD_DIM':16,
        'AH33_KV_LEN':7,'AH33_KV_MAX':32,'AH33_PROJECTION_PERIOD':6,
        'AH33_QK_START':819,'AH33_SCORE_BANK':15,'AH33_SCORE_OFFSET':0,
        'AH33_UPU0_CP_WORDS':293,'AH33_UPU0_DP_WORDS':54,
        'AH33_UPU1_CP_WORDS':458,'AH33_UPU1_DP_WORDS':31,
        'AH33_UPU2_CP_WORDS':366,'AH33_UPU2_DP_WORDS':23,
        'AH33_UPU3_CP_WORDS':180,'AH33_UPU3_DP_WORDS':16,
        'AH33_MAX_FIRST_SCORE':914,'AH33_MONITOR_START':1282,
        'AH33_POST_START':1280,'AH33_WO_W_PREFETCH':1641,
        'AH33_WO_TPU_PREFILL':1642,'AH33_WO_A_READER':1665,
        'AH33_WO_DESCRIPTOR':1678,'AH33_WO_FIRST_A':1709,
        'AH33_DONE_ROUTE_START':2186,'AH33_POST_SETUP':38,
    }
    native=[645,637,636,639,128,95,100]
    budget={'mode':'full','cp':[parameters[f'AH33_UPU{u}_CP_WORDS'] for u in range(4)],
            'dp':[parameters[f'AH33_UPU{u}_DP_WORDS'] for u in range(4)],
            'native':native,'formal_parameters':parameters}
    return '',budget
    source=''
    parameters={name:int(value) for name,value in re.findall(
        r'localparam\s+integer\s+(AH33_\w+)\s*=\s*(\d+)\s*;',source)}
    names=('D_MODEL','NUM_HEADS','HEAD_DIM','KV_LEN','KV_MAX','PROJECTION_PERIOD')
    if tuple(parameters['AH33_'+name] for name in names)!=(32,2,16,7,32,6):
        raise ValueError('正式Decode须保持已确认的D32/H2、有效KV8、六拍投影合同')
    native=[]
    for name in ('native0','native1','native2','native3','tpu','dsw','uctl'):
        match=re.search(r'\b'+name+r'\(\);\s*for\(z=(\d+);z<1024;',source)
        if match is None:raise ValueError(f'正式汇编缺少{name}镜像长度')
        native.append(int(match[1]))
    budget={'mode':'full','cp':[parameters[f'AH33_UPU{u}_CP_WORDS'] for u in range(4)],
            'dp':[parameters[f'AH33_UPU{u}_DP_WORDS'] for u in range(4)],
            'native':native,'formal_parameters':parameters}
    return source,budget


def run(mode,scenario,projection_period=6):
    assert sys.platform=="linux" and sys.executable=="/usr/bin/python3"
    stamp=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder=_scratch(stamp+"-"+mode+"-"+scenario)
    folder.mkdir(parents=True);print("RUN_DIR:",folder,flush=True)
    if mode=='full':
        source,budget=formal_program()
    else:
        source,budget=build(mode,projection_period)
    write(folder/"program.v",source);write(folder/"budget.json",json.dumps(budget,indent=2)+"\n")
    banks=fixture(scenario);ref=cref(folder,banks)
    if mode=="wo":
        for j in range(32):banks[8+j%4][32+j//4]=ref["attn_out"][j]
    elif mode=="qk":
        banks[14][:32]=ref["q"]
        banks[12]=ref["k_cache"].copy()
    elif mode=='post':
        banks[15][:16]=ref['scaled_score'][:16];banks[15][256:258]=ref['max_score'][:2];banks[13]=ref['v_cache'].copy()
    with tempfile.TemporaryDirectory(prefix="codex_ah31_",dir="/tmp") as temp:
        work=Path(temp);(work/"run/in").mkdir(parents=True);(work/"run/out").mkdir()
        common=(ROOT/"hw/test/upc/upc_common.v").read_text()
        for name in set(re.findall(r'"(\./run/in/[^"]+)"',common)):write(work/name,("0\n"*1024))
        wrapper="module UASM_run;\ninteger i,j,k; reg [31:0] cp_instr; reg [75:0] dp_instr; reg [159:0] dsw_instr;\n"+f'{BT}include "{ROOT}/hw/test/u2chip/u2chip_configure.v"\n'+f'{BT}include "{ROOT}/hw/test/u2chip/u2chip_common.v"\n'
        wrapper+=f'{BT}include "{ROOT}/sw/design/uasm/UASM_lib.v"\n'+f'{BT}include "{folder}/program.v"\nendmodule\n'
        write(work/"wrapper.v",wrapper)
        execute(["iverilog","-g2012","-DAH33_EXTERNAL_INPUTS","-I",ROOT,"-o",work/"uasm.vvp",work/"wrapper.v"],work,folder/"assemble.log")
        execute(["vvp",work/"uasm.vvp"],work,folder/"uasm.log")
        for bb in range(16):prog_hex.put(work, "udm", banks[bb], upt=0, index=bb)
        shutil.copytree(work/"run/in",folder/"run/in")
        write(folder/"observer.c",OBSERVER_SOURCE)
        execute(["gcc","-std=c11","-O2","-Wall","-Wextra","-Werror","-Wno-misleading-indentation","-shared","-fPIC",
                 "-I/usr/include/iverilog",folder/"observer.c","-o",folder/"observer.vpi"],folder,folder/"observer_build.log")
        try:execute(["vvp","-M",folder,"-m","observer",MODEL],work,folder/"model.log")
        finally:shutil.copytree(work/"run/out",folder/"run/out")
    return {'wo':check_wo,'qk':check_qk,'qkv':check_qkv,'qkv6':check_single_upt,'qkv_qkt':check_single_upt,'post':check_post,'full':check_full}[mode](folder,banks,ref,budget)
PUBLIC_INPUT_BEGIN = "    // BEGIN DELIVERED_INPUTS\n"
PUBLIC_INPUT_END = "    // END DELIVERED_INPUTS\n"


def public_program_parts(source):
    """取出初始化输入块外的设备程序，供生成和独立运行核对。"""
    before, begin, rest = source.partition(PUBLIC_INPUT_BEGIN)
    _, end, after = rest.partition(PUBLIC_INPUT_END)
    if not begin or not end:
        raise ValueError("正式 .v 缺少交付输入块边界")
    return before, after


def render_public_inputs(case, scenario, banks, external_macro):
    """把原始 bank 数据编入 .v，保留外部输入模式和公共输出格式。"""
    if len(banks) != 16 or any(len(words) != 1024 for words in banks):
        raise ValueError("交付输入必须包含16个完整UDM bank")
    lines = [
        PUBLIC_INPUT_BEGIN.rstrip("\n"),
        f"{BT}ifndef {external_macro}",
        "    begin : delivered_inputs",
        "        integer output_fd, bank_index, word_index;",
        "        reg [31:0] input_words [0:16383];",
        "        // 各 bank 初始化为检查器采用的哨兵值，再覆盖实际原始输入。",
        "        for (bank_index = 0; bank_index < 16; bank_index = bank_index + 1)",
        "            for (word_index = 0; word_index < 1024; word_index = word_index + 1)",
        "                input_words[bank_index * 1024 + word_index] = 32'h91370000 + bank_index * 2048 + word_index;",
    ]
    for bank, words in enumerate(banks):
        changed = [
            (offset, value) for offset, value in enumerate(words)
            if value != 0x91370000 + bank * 2048 + offset
        ]
        if changed:
            lines.append(f"        // UDM bank {bank}")
        for offset, value in changed:
            lines.append(f"        input_words[{bank * 1024 + offset}] = 32'h{value:08x};")
    metadata = json.dumps({"case": case, "scenario": scenario}, ensure_ascii=True)
    lines.extend([
        "        for (bank_index = 0; bank_index < 16; bank_index = bank_index + 1) begin",
        '            output_fd = $fopen($sformatf("./run/in/udm_mb%0d_init.hex", bank_index), "w");',
        f'            if (output_fd == 0) $fatal(1, "{case}: cannot write current input image");',
        "            for (word_index = 0; word_index < 1024; word_index = word_index + 1)",
        '                $fdisplay(output_fd, "%08h", input_words[bank_index * 1024 + word_index]);',
        "            $fclose(output_fd);",
        "        end",
        f'        output_fd = $fopen("./run/in/{case}_inputs.json", "w");',
        f'        if (output_fd == 0) $fatal(1, "{case}: cannot write current input metadata");',
        f'        $fdisplay(output_fd, "%s", {json.dumps(metadata)});',
        "        $fclose(output_fd);",
        "    end",
        f"{BT}endif",
        PUBLIC_INPUT_END.rstrip("\n"),
    ])
    return "\n".join(lines) + "\n"


def prepare_public(assembly_root, scenario):
    """开发阶段为所选场景生成自包含 .v。"""
    target = assembly_root.resolve() / "app/aihot" / "ah33_mha_decode" / CASE_V
    before, after = public_program_parts((HERE / CASE_V).read_text(encoding="utf-8"))
    block = render_public_inputs(HERE.name, scenario, fixture(scenario), "AH33_EXTERNAL_INPUTS")
    write(target, before + block + after)


def public_artifacts():
    """公共入口已完成装配和仿真；检查器只读取同次输入及公共日志。"""
    public_root = Path.cwd().resolve()
    log = Path(os.environ.get("PUT_CASE_LOG") or public_root / "run/out/run_sim.log").resolve()
    if not log.is_relative_to(public_root):
        raise ValueError("公共模型日志不属于本次运行目录")
    console = log.read_text(encoding="utf-8")
    if (">> Simulation Start" not in console or ">> Simulation End" not in console
            or re.search(r"%Error|FATAL|Assertion failed|readmem.*not found|Reached max sim time",
                         console, re.I)):
        raise ValueError("公共模型没有正常完成，或输入装载失败")
    if not (re.search(r"^\+ .*\.(?:vrl|vvp)\s*$", console, re.M)
            or re.search(r"^\./.*\.(?:vrl|vvp)\s*$", console, re.M)):
        raise ValueError("本次日志没有公共 .vrl/.vvp 执行记录")
    case_ok = re.search(r"^-case\s*:\s*" + re.escape(HERE.name) + r"(?:_fp32)?\s*$", console, re.M)
    case_ok = case_ok or re.search(r"^-case\s*:\s*ah33[_-]mha_decode(?:_fp32)?\s*$", console, re.M)
    if not case_ok and not os.environ.get("PUT_CASE_LOG"):
        raise ValueError("公共仿真日志对应其他用例")
    inputs_path = public_root / f"run/in/{HERE.name}_inputs.json"
    if not inputs_path.is_file():
        inputs_path = public_root / "run/in/ah33_mha_decode_inputs.json"
    if inputs_path.is_file():
        metadata = json.loads(inputs_path.read_text(encoding="utf-8"))
        if metadata.get("case") not in (HERE.name, "ah33_mha_decode"):
            raise ValueError("公共输入与用例不匹配")
    else:
        metadata = {"case": HERE.name, "scenario": "release-vvp"}
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    folder = _scratch(stamp + "-public-" + metadata["scenario"])
    folder.mkdir(parents=True)
    shutil.copytree(public_root / "run/in", folder / "run/in")
    (folder / "run/out").mkdir()
    for pattern in ("dsw_di*.log", "dsw_do*.log", "upu*_inst.log",
                    "dsw_inst.log", "tpu_inst.log", "uctl_inst.log", "uctl_port.log"):
        for path in (public_root / "run/out").glob(pattern):
            shutil.copy2(path, folder / "run/out" / path.name)
    shutil.copy2(log, folder / "simulation.log")
    for name in (CASE_C, Path(__file__).name):
        shutil.copy2(HERE / name, folder / name)
    banks = []
    for bank in range(16):
        words = prog_hex.words(folder, "udm", upt=0, index=bank)
        if len(words) != 1024:
            raise ValueError(f"bank{bank} 原始输入不完整")
        banks.append([int(value) for value in words])
    hits = re.findall(r"^\+ (.*\.(?:vrl|vvp))\s*$", console, re.M) or re.findall(r"^(\./.*\.(?:vrl|vvp))\s*$", console, re.M)
    model = Path(hits[-1])
    if not model.is_absolute():
        model = public_root / model
    metadata.update({"entry": "run_all.py -sim", "public_root": str(public_root),
                     "model": str(model.resolve()), "model_sha256": sha(model),
                     "hardware_verified": False})
    write(folder / "inputs.json", json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print("RUN_DIR:", folder, flush=True)
    return folder, banks, metadata


def public_trace(folder, banks):
    """按公共 DI、已执行路由和已记录 DO 检查请求；不冒充 RAM/FIFO 内部采样。"""
    errors = []
    def rows(name):
        path = folder / "run/out" / name
        result = []
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if any(re.search("[xz]", word, re.I) for word in fields):
                raise ValueError(f"公共日志含未知值：{name}")
            result.append(fields)
        if [int(row[0]) for row in result] != list(range(len(result))):
            raise ValueError(f"公共日志周期不连续：{name}")
        return result
    di = [[[int(f[1]), int(f[2], 16), int(f[3])] for f in rows(f"dsw_di{p}.log")]
          for p in range(38)]
    instructions = rows("dsw_inst.log")
    if any(len(values) != len(instructions) for values in di):
        raise ValueError("公共端口日志和指令日志不属于同一个完整运行")
    route, routes = 0, []
    for fields in instructions:
        cycle, word = int(fields[0]), int(fields[2], 16)
        destination = (word >> 32) & 31
        if not word >> 63 and (word >> 37) & 31 == 0 and 16 <= destination < 30:
            shift = 32 * (destination - 16)
            updated = (route & ~(MASK << shift)) | ((word & MASK) << shift)
            route = updated
        routes.append(route)
    observed = {}
    for path in (folder / "run/out").glob("dsw_do*.log"):
        port = int(path.stem[6:])
        observed[port] = [[int(f[1]), int(f[2], 16), int(f[3])] for f in rows(path.name)]
        if len(observed[port]) != len(routes):
            raise ValueError(f"{path.name} 未覆盖完整运行")
    tr = defaultdict(list)
    route_errors, blocked, zero_mask = [], [], []
    for cycle, route in enumerate(routes):
        for port in range(74):
            selection = (route >> (6 * port)) & 63
            valid, value, _ = di[selection - 1][cycle] if 1 <= selection <= 38 else (0, 0, 1)
            ready = None
            if port in observed:
                actual = observed[port][cycle]
                if (actual[0] != valid or (valid and actual[1] != value)):
                    route_errors.append([cycle, port, actual, [valid, value]])
                ready = actual[2]
            if not valid:
                continue
            if ready is not None and ready != 1:
                blocked.append([cycle, port])
            tr["D"].append([cycle, port, value, ready])
    if route_errors:
        errors.append("已记录 DO 与公共 DI/执行路由不一致")
    if blocked:
        errors.append("出现非持续就绪事务，不能使用本例持续 ready 的请求检查")
    ports = {port: {row[0]: row[2] for row in tr["D"] if row[1] == port} for port in range(74)}
    request_memory = [row.copy() for row in banks]
    for port in range(16):
        addresses, data = ports[24 + 3 * port], ports[25 + 3 * port]
        if not addresses.keys() <= data.keys():
            errors.append(f"UDM p{port} 存在没有同拍数据的写地址")
        for cycle in sorted(addresses.keys() & data.keys()):
            address = addresses[cycle]
            mask, mode, offset = (address >> 10) & 65535, (address >> 26) & 3, address & 1023
            if not mask:
                zero_mask.append([cycle, port, address, data[cycle]])
                continue
            if mode != 0 or mask & (mask - 1):
                errors.append(f"UDM p{port} 出现本例未约定的写地址 {address:08x}")
                continue
            bank = mask.bit_length() - 1
            tr["W"].append([cycle, bank, offset, data[cycle]])
        for cycle, address in ports[26 + 3 * port].items():
            mask, mode = (address >> 10) & 65535, (address >> 26) & 3
            if mode == 2:
                mask = 1 << port
            for bank in range(16):
                if mask & (1 << bank):
                    tr["R"].append([cycle, bank, address & 1023])
    tr["W"].sort()
    tr["R"].sort()
    for cycle, bank, address, value in tr["W"]:
        request_memory[bank][address] = value
    pc_rows = [rows(f"upu{u}_inst.log") for u in range(8)]
    pc_rows += [rows(name + "_inst.log") for name in ("tpu", "dsw", "uctl")]
    if any(len(records) != len(routes) for records in pc_rows):
        raise ValueError("公共 PC 日志未覆盖同次完整运行")
    tr["P"] = [[cycle] + [int(records[cycle][1]) for records in pc_rows] for cycle in range(len(routes))]
    tr["END"] = [[len(routes) - 1, 0]]
    observation = {"source": "公共 DI/DO 日志及已执行 DSW 路由；W/R 为请求，非物理 RAM 采样",
                   "clock": "公共 TB 原始 cyc 编号，不转换为历史 VPI 采样周期",
                   "errors": errors, "route_mismatches": route_errors[:12],
                   "blocked_transactions": blocked[:12],
                   "zero_bank_mask_words": zero_mask, "unlogged_DO_ready": None,
                   "observed_DO": sorted(observed), "model_cycles": len(routes),
                   "route_comparison_pass": not route_errors and not blocked}
    return tr, [value for row in request_memory for value in row], observation


def main():
    global MODEL,MODEL_ORIGIN
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["wo","qk","qkv","qkv6","qkv_qkt","post","full"],default="full");p.add_argument("--scenario",default="regular")
    p.add_argument("--model",type=Path,help='显式复用历史Icarus模型；默认只检查公共.vrl产物')
    p.add_argument('--assembly-root',type=Path,help='开发时显式生成包含原始输入的用例 .v')
    p.add_argument('--projection-period',type=int,choices=[6,7],default=6,help='仅用于新单UPT阶段模式；7为同范围基线')
    p.add_argument('--generate',action='store_true',help='生成所选完整或QKV/QK阶段程序，不运行模型')
    p.add_argument('--replay',type=Path,help='只读重放完整运行目录的报告与轨迹，不装配或仿真')
    args=p.parse_args()
    if args.assembly_root:
        prepare_public(args.assembly_root,args.scenario);return 0
    if args.replay:
        if args.generate or args.mode!='full':p.error('--replay仅支持完整存档，不能与--generate组合')
        return replay_full(args.replay)
    if args.generate:
        if args.mode!='qkv_qkt':p.error('完整Decode直接使用正式.v；--generate仅保留历史qkv_qkt阶段入口')
        source,budget=build(args.mode,args.projection_period)
        name='ah33_mha_decode_qkv_qkt.v'
        write(HERE/name,source)
        print(json.dumps(budget),flush=True);return 0
    if args.model is None:
        if args.mode!='full':p.error('公共入口只检查正式完整程序；历史阶段运行须显式指定--model')
        folder,banks,metadata=public_artifacts()
        source,budget=formal_program();write(folder/'program.v',source)
        ref=cref(folder,banks);tr,actual,observation=public_trace(folder,banks)
        metadata['observation']=observation
        return check_full(folder,banks,ref,budget,tr=tr,actual=actual,public=metadata)
    MODEL_ORIGIN=args.model.resolve();MODEL=model_with_upu7_image(MODEL_ORIGIN)
    return run(args.mode,args.scenario,args.projection_period)
if __name__=="__main__":raise SystemExit(main())

