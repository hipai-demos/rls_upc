```text
# 0. Background

File: README.md

Description:
    Readme file for UPC(Unified and Ultra Processing from HiPAI, corresponding to GPC of Nvidia GPGPU)
    1. Directory
    2. How to run
    3. Change log

Revision:
	Initial version. HiPAI, 2026/12/06

# 1. Directory

HiPAI_UPC
	|- README.md                       // 当前文件：基本介绍
	|- doc                             // 设计、验证说明文档
	|- app                             // 用例代码
	|	|- l1_xxx                      // 基本指令测试用例
	|	|	|- l1_compute.c            // ref c
	|	|	|- l1_compute.hex          // hex for upc
	|	|	|- l1_compute_check.py     // bitmath and perf check script
	|	|	`- check_report.md         // check report
	|	|- aih11_rope                  // ai相关用例
	|	|- cw30_fir_lowpass            // 一般图、信号处理相关用例
	|	|- coremark_M1                 // cpu coremark相关用例，分段
	|- sw                              // 软件工具 - comming
	|- hw                              // 硬件文件
	|	|- upc_rls_nw.vvp              // 硬件仿真编译后的可执行文件
	|- run                             // 运行脚本
	`- run_all.py                      // 运行脚本顶层

# 2. How to Run

## 2.0 oneshot command

cd $HiPAI_UPC

./run_all.py -case l1_compute                          // run 1 case
	// sw compile                                          // comming
	cp ./app/l1_compute/l1_compute.hex run/in/prog.hex     // send hex to hw sim
	./upc_rls_noVCD.vvp                                    // hw sim
	./app/l1_compute/l1_compute_check.py                   // check result
./run_all.py -regression                              // regression all cases

# 3. Change Log

2026/12/06: Initial UPC hardware replay release package.
2026/12/08: Decouple checker dependencies, add shared release_bitmatch.py engine, and update 62 cases (95 total).
2026/12/09: Fix summary parsing for cw24/aih18/aih19, verify 95/95 PASS, and archive logs under run/log/20261209-092609/.
2026/12/11: 更新 14 个 case_world 与 8 个 aihot_fp32 优化实现，新增 l1_dep2_safesoftmax（共 96 例），29 个更新用例实测全部通过并归档日志至 run/log/20261211-163310/。

# EoF
```