#!/usr/bin/env python3
"""Online Softmax 2H/4H checker.

Revision 2026-12-03, Codex: keep the original-order C prefix update as the
independent oracle for the device's delayed six-position FMUL feedback.

历史修订
修订 2026-11-30，Codex：性能段输出本实现的 fp32 主精度。
修订 2026-11-10：核对ping-pong重缩放/EXP缓存的全部中间值、双路FDIV和固定阶段II，原序sum及C/cmodel保持。
修订 2026-11-05：默认32项、chunk=8，保留四块及完整结果检查。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：无参数检查公共流程的实际输入/输出；--run 保留独立输入和运行。
修订 2026-11-09：核对全部算法写事务及最终32项真实UDM写回，以末笔写接受计时。
修订 2026-11-09：重缩放只遍历已有输出，完整检查80笔算法中间写和32笔最终输出。
"""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"aih18_safety_softmax"))
from ah18_safety_softmax_check import Expected, cli, ordered


def expected19(ref, all_words, banks):
    exp=Expected()
    lanes=len(all_words)//8
    for s in range(lanes//4):
        values=all_words[32*s:32*s+32]
        yy,cc,(peaks,alphas,levels)=ref.frame(values,(32,8),3)
        exp.out.extend(yy)
        exp.standard.extend(cc)
        for b in range(4):
            lane=4*s+b
            best=ordered(0xFF800000)
            total=0
            for j in range(8):
                i=8*b+j
                best=max(best,ordered(values[i]))
                exp.add(banks["m"],lane,best)
                e=ref.exponent(values[i],peaks[b])
                exp.add(banks["e"],lanes*j+lane,e)
                total=ref.add(total,e)
                if b==0:
                    premult=e
                    for alpha in alphas[1:]:
                        premult=ref.mul(premult,alpha)
                    exp.add(banks["pre"],8*s+j,premult)
                exp.add(banks["out"],32*s+i,yy[i])
            if b:
                exp.add(banks["m"],lane,ordered(peaks[b]))
            neg=peaks[b]^0x80000000
            exp.add(banks["m"],lane,neg)
            exp.add(banks["alpha"],lane,neg)
            exp.add(banks["alpha"],lane,alphas[b])
            exp.add(banks["m"],8+lane,total)
            exp.add(banks["m"],48+lane,levels[b])
        exp.add(banks["m"],64+s,ref.inv(levels[-1]))
    return exp


AH19=(19,"ah19_online_softmax",32,
      (dict(raw=0,out=1,m=3,alpha=4,pre=6,e=7),dict(raw=2,out=8,m=9,alpha=10,pre=11,e=12)),expected19)

if __name__=="__main__":
    raise SystemExit(cli(AH19,HERE))
