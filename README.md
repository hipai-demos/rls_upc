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

# EoF
```