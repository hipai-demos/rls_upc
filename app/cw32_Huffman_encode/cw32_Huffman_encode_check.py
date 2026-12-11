#!/usr/bin/env python3
"""Verify Huffman runtime traffic and packed results against the standalone C."""
from collections import Counter
from ctypes import CDLL, POINTER, Structure, byref, c_int32, c_uint8, c_uint32
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TAG=0x03000000
INPUT,FREQ,ACTIVE,NODES,PREFIX,TABLE,BITS,META=(0x400<<i for i in range(8))
SIMEND=0x1EF00000000
MASK=0xffffffff
ROUTES={26:8,27:9,28:8,8:20}

def require(predicate, reason):
    if not predicate:
        raise AssertionError(reason)

def exact(actual, expected, kind):
    if actual==expected:
        return
    if isinstance(actual,list) and isinstance(expected,list):
        for i,(x,y) in enumerate(zip(actual,expected)):
            if x!=y:
                raise AssertionError(f"{kind}[{i}]: {x!r} != {y!r}")
        raise AssertionError(f"{kind}: {len(actual)} != {len(expected)} words")
    if isinstance(actual,dict) and isinstance(expected,dict):
        for key in sorted(actual.keys() | expected.keys()):
            if actual.get(key)!=expected.get(key):
                raise AssertionError(f"{kind} at C{key}: {actual.get(key)!r} != {expected.get(key)!r}")
    raise AssertionError(f"{kind}: {actual!r} != {expected!r}")

def words(path):
    return [int(s,16) for s in path.read_text().split()]

def ticks(path, end):
    live={}
    col=None
    count=0
    for line in path.read_text().splitlines():
        parts=line.split()
        if not parts:
            continue
        if parts[0]=='#':
            col=parts[1:]
            continue
        require(col is not None and len(parts)==4,"bad traffic trace "+path.name)
        v=dict(zip(col,parts))
        t=int(v['cyc'])
        require(t==count,f"{path.name}: missing or duplicate clock C{count}")
        count+=1
        if v['vld']=='1':
            require(v['rdy']=='1' and t<end,f"{path.name}: blocked or post-end valid at C{t}")
            live[t]=int(v['data'],16)
    require(count>end,f"{path.name}: trace ends before SIMEND")
    return live

def self_jump(pc):
    return 0x9000000000000000 | (pc<<48) | 0xffffffffffff

def native(root):
    counts={}
    ends=[]
    simend=-1
    parked={}
    for unit in ("uctl","dsw","upu4"):
        suffix="_cp" if unit.startswith("upu") else ""
        image=words(root/f"run/in/{unit}{suffix}_iram_init.hex")
        require(len(image)==1024,f"{unit}: invalid IRAM length")
        used=max((index+1 for index,word in enumerate(image) if word), default=0)
        counts[unit]=used
        count=0
        last_work=-1
        for line in (root/f"run/out/{unit}_inst.log").read_text().splitlines():
            parts=line.split()
            if not parts or parts[0]=='#':
                continue
            t,pc=int(parts[0]),int(parts[1])
            w=int(parts[2],16)
            require(t==count and 0<=pc<used and image[pc]==w,f"{unit}: mismatched Native at C{count}")
            count+=1
            if unit=="dsw":
                require(pc==min(t,14), f"DSW route changed or left park at C{t}")
            if unit=="uctl" and 0<=simend<t:
                require(pc==used-1, f"UCTL did not stay parked after SIMEND at C{t}")
            if unit.startswith("upu") and pc != used-1:
                last_work=t
            if unit=="uctl" and w==SIMEND:
                require(simend==-1,"SIMEND emitted more than once")
                simend=t
        ends.append(count)
        if unit.startswith("upu"):
            park_word=0x8a00ffffffffffff
            require(0 <= last_work < simend and image[used-1]==park_word,
                    f"{unit}: no complete Native park before SIMEND")
            parked[unit]=last_work+1
        if unit=="uctl":
            require(count>simend+1 and image[used-1]==self_jump(used-1),
                    "UCTL has no post-SIMEND park")
        if unit=="dsw":
            require(used==15 and image[14]==0x8a00ffffffffffff
                    and [word>>32 for word in image[:14]]==list(range(16,30)),
                    "DSW must configure all route words then park")
            route=sum((word&MASK)<<(32*i) for i,word in enumerate(image[:14]))
            exact(route,sum((di+1)<<(6*do) for do,di in ROUTES.items()),"static DSW route")
    require(simend>=0 and all(count>simend for count in ends),"incomplete SIMEND Native trace")
    return simend,counts,max(parked.values())

class Node(Structure):
    _fields_=[("sym",c_int32),("freq",c_int32),("left",c_int32),("right",c_int32)]

def reference(source, payload, n, cap):
    with TemporaryDirectory(prefix="cw32_ref_") as tmp:
        so=Path(tmp)/'huff.so'
        subprocess.run(["gcc","-std=c11","-Wall","-Wextra","-Werror","-O2","-shared","-fPIC",
                        "-DCASE_NO_MAIN",str(source),"-o",str(so)],check=True)
        lib=CDLL(str(so))
        f=lib.Huffman_encode
        f.argtypes=[POINTER(c_uint8),c_int32,POINTER(c_uint8),c_int32,POINTER(c_uint32),
                    POINTER(c_int32),POINTER(c_int32),POINTER(Node),POINTER(c_int32)]
        f.restype=c_int32
        def call(size):
            msg=(c_uint8*len(payload))(*payload)
            out=(c_uint8*size)()
            codes=(c_uint32*256)()
            lengths=(c_int32*256)()
            nbits=c_int32()
            nodes=(Node*512)()
            count=c_int32()
            root=f(msg,n,out,size,codes,lengths,byref(nbits),nodes,byref(count))
            return root,nbits.value,count.value,list(out),list(codes),list(lengths),nodes
        result=call(cap)
        tree=call(max(cap,1024)) if result[0]==-1 else result
        require(tree[0]>=0,"C tree oracle failed")
        return result, tree

def encode_node(node):
    if node.left<0:
        return TAG | node.freq<<16 | node.sym<<8 | 255
    return TAG | node.freq<<16 | node.right<<8 | node.left

def expected_state(result, tree, payload, cap):
    r,nbits,nn,output,codes,lengths,_=result
    root,_,total,_,_,_,nodes=tree
    state={META:TAG | nn<<17 | nbits<<7 | (r+1), META+1:total}
    expected_writes={}
    def collect(addr, word, kind):
        state[addr]=word
        expected_writes.setdefault(kind,[]).append((addr,word))
    hist=Counter()
    for v in payload:
        hist[v]+=1
        collect(FREQ+v,hist[v],"frequency")
    def active_word(index):
        return TAG | nodes[index].freq<<8 | index
    leaves=[i for i in range(total) if nodes[i].left<0]
    active=leaves.copy()
    for index in active:
        collect(ACTIVE+index,active_word(index),"active")
    for index in range(len(active),total):
        a=min(range(len(active)),key=lambda i:nodes[active[i]].freq)
        ai=active[a]
        if a!=0:
            active[a]=active[0]
            collect(ACTIVE+a,active_word(active[a]),"active")
        bi=min(range(1,len(active)),key=lambda i:nodes[active[i]].freq)
        exact((nodes[index].left,nodes[index].right),(ai,active[bi]),"C active tie")
        if bi!=len(active)-1:
            if bi!=1:
                active[bi]=active[1]
                collect(ACTIVE+bi,active_word(active[bi]),"active")
            active[1]=active[-1]
            collect(ACTIVE+1,active_word(active[1]),"active")
        active[0]=index
        collect(ACTIVE,active_word(index),"active")
        active.pop()
    for i in range(total):
        collect(NODES+i,encode_node(nodes[i]),"nodes")
    if total:
        prefixes={root:(0,0)}
        collect(PREFIX+root,TAG,"prefix")
        for idx in range(root,-1,-1):
            code,length=prefixes[idx]
            node=nodes[idx]
            if node.left<0:
                c,l=codes[node.sym],lengths[node.sym]
                exact((code,max(length,1)),(c,l),"C leaf code")
                collect(TABLE+node.sym,TAG | l<<16 | c,"table")
            else:
                for bit,child in enumerate((node.left,node.right)):
                    prefixes[child]=(code*2+bit,length+1)
                    collect(PREFIX+child,TAG | ((length+1)<<16) | (code*2+bit),"prefix")
    for i in range(cap if r<0 else (nbits+7)//8):
        collect(BITS+i,output[i],"bytes")
    expected_writes["metadata"]=[(META+1,total),(META,state[META])]
    return state,expected_writes

def main():
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path.cwd()
    source=Path(__file__).with_name("cw32_Huffman_encode.c")
    end,used,last_park=native(root)
    image=words(root/"run/in/udm_mb0_init.hex")
    require(len(image)==1024,"invalid input image")
    n=c_int32(image[0]).value
    cap=image[1]
    payload=image[2:2+max(0,n)]
    require(0<=cap<=128 and n<=64 and all(0<=sym<256 for sym in payload),"invalid input descriptor")
    # The physical buffers form a fresh frame, including the bytes C clears before packing.
    for bank in range(1,8):
        exact(words(root/f"run/in/udm_mb{bank}_init.hex"),[0]*1024,f"MB{bank} prefill")
    result,tree=reference(source,payload,n,cap)
    expected,expected_writes=expected_state(result,tree,payload,cap)
    live={i:ticks(root/f"run/out/dsw_di{i}.log",end) for i in (8,9,10,11,20,22)}
    # The current model exposes the four sampled UDM DOs below. Other
    # endpoints are attested by Native routing and the input/response trace.
    for do in (26,27,28):
        path=root/f"run/out/dsw_do{do}.log"
        exact(ticks(path,end),live[ROUTES[do]],f"DO{do} route payload")
    exact({i:live[i] for i in (10,11,22)}, {10:{},11:{},22:{}}, "parked secondary port")
    split=[t+1 for t,v in live[9].items() if v==META+1]
    require(len(split)==1, "missing or duplicate tree phase commit")
    tx=[]
    reads={}
    for did,dia,mrd,unit in ((8,9,20,"tree"),(8,9,20,"encode")):
        first=unit=="tree"
        ds={t:w for t,w in live[did].items() if (t < split[0])==first}
        ads={t:w for t,w in live[dia].items() if (t < split[0])==first}
        ret={t:w for t,w in live[mrd].items() if (t < split[0])==first}
        seq=[(t,v) for t,v in ds.items() if t not in ads]
        reads[unit]=seq
        exact(list(ret),[t+2 for t,_ in seq],f"{unit} MRD phase")
        for t,addr in seq:
            tx.append((t,addr,"R",ret[t+2],unit))
        for t,addr in ads.items():
            require(t in ds,f"{unit}: unpaired write C{t}")
            w=ds[t]
            mask=(w>>10)&0xffff
            require(w>>26==0 and mask.bit_count()!=1,
                    f"{unit}: write data would select a read bank C{t}")
            tx.append((t,addr,"W",w,unit))
    memory={INPUT+i:w for i,w in enumerate(image)}
    actual_writes={}
    names={FREQ:"frequency",ACTIVE:"active",NODES:"nodes",PREFIX:"prefix",
           TABLE:"table",BITS:"bytes",META:"metadata"}
    occupied=set()
    done=handoff=None
    for t,addr,kind,val,unit in sorted(tx):
        bank=addr&~1023
        require((t,bank) not in occupied and bank in {INPUT,*names},
                f"C{t}: collision or unknown bank at 0x{addr:x}")
        occupied.add((t,bank))
        if kind=="R":
            exact(val,memory.get(addr,0),f"{unit} MRD C{t+2} addr=0x{addr:x}")
            if unit=="encode":
                require(handoff is not None and t>handoff,"M5 read before tree handoff")
            continue
        require(bank!=INPUT,f"{unit}: writes read-only input at C{t}")
        require(done is None,"post-completion write")
        require(unit==("tree" if bank in (FREQ,ACTIVE,NODES) or addr==META+1 else "encode"),
                f"{unit}: unauthorized bank at C{t}")
        actual_writes.setdefault(names[bank],[]).append((addr,val))
        memory[addr]=val
        if addr==META+1:
            handoff=t+1
        if addr==META:
            done=t+1
    require(done is not None and handoff is not None,"missing phase commits")
    for kind in names.values():
        exact(actual_writes.get(kind,[]),expected_writes.get(kind,[]),kind)
    for addr,w in expected.items():
        exact(memory.get(addr,0),w,f"final word 0x{addr:x}")
    exact([a for _,a in reads["tree"] if INPUT<=a<INPUT+1024],
          [INPUT]+list(range(INPUT+2,INPUT+2+len(payload))),"histogram input order")
    encode_input=[a for _,a in reads["encode"] if INPUT<=a<INPUT+1024]
    if n<=0:
        exact(encode_input, [], "empty packer input")
    else:
        require(2<len(encode_input)<=len(payload)+2,"invalid packer input count")
        exact(encode_input, list(range(INPUT,INPUT+len(encode_input))), "packer input order")
        if result[0]>=0:
            exact(len(encode_input), len(payload)+2, "complete packer input")
    require(all(reads[unit] and reads[unit][-1][0]+2<done for unit in ("tree","encode"))
            and done<end, "business read or return after status")
    drain=end-max(done,last_park)
    require(drain>=16, f"SIMEND C{end}: only {drain} quiet cycles after commit and park")
    delay=done-reads["tree"][0][0]
    avg=delay/n if n>0 else None
    print(f"C root={result[0]} nbits={result[1]} nodes={result[2]} used IRAM {used}")
    print(f"MRA={reads['tree'][0][0]} tree_commit={handoff} status_commit={done} "
          f"last_park={last_park} SIMEND={end} drain={drain}")
    print("=== PERFORMANCE (UPT0) ===")
    print("dtype          : int32")
    print("core           : Medm/UPT0")
    print("alu count      : 2 (single Medm)")
    print(f"input num      : {max(n,0)}")
    if avg is None:
        print("net throughput : N/A (empty frame)")
        print("per-alu ii     : N/A (empty frame)")
        print("e2e throughput : N/A (empty frame)")
    else:
        print(f"net throughput : {avg:.6f} cyc/byte")
        print(f"per-alu ii     : {2*avg:.6f} alu*cyc/byte")
        print(f"e2e throughput : {avg:.6f} cyc/input")
    print(f"e2e delay      : {delay} cyc")
    print("=== SUMMARY ===")
    print(f"bit_match      : {len(expected)}")
    print("bit_mismatch   : 0")
    print("RESULT         : PASS")

if __name__=="__main__":
    try:
        main()
    except (AssertionError,OSError,ValueError,subprocess.CalledProcessError) as error:
        print(f"ERROR: {error}")
        print("RESULT         : FAIL")
        sys.exit(1)
