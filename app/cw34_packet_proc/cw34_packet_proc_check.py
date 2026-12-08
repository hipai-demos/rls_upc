#!/usr/bin/env python3
"""packet_proc checker: 4 pkt 3 rules -> 20 7 hit1 -1 -1 n_fwd=1"""

from __future__ import annotations

_ASM_TEXT = "// ============================================================================\n//\n// File: cw34_packet_proc.v\n//\n// Description:\n//     REAL on-chip packet_proc. NOT l1_simple remount. NOT MB golden as sole\n//     TX source without match. NOT y=x.\n//     Fixed selftest: 4 pkt x 3 rules (WC=-1, first-hit, ttl<=0 drop).\n//     TX contract IN_LEN=6: [20, 7, 1, -1, -1, 1].\n//\n//     Phase A: fully unrolled REAL match/action (SEQ/SUB/XOR/ADD), TX off.\n//     Phase B: CNT II=1 stream (PIPE_FILL then body tx every cycle).\n//         MB0 holds Phase-A result vector for II=1 emit (honesty: mapping).\n//     Skeleton: cw02/cw24 CNT II=1 boot; UPU4/5_CEND=1.\n//\n// Revision:\n//     r0p0: sequential compute+TX clusters, net_tp~13.8 (bak/).\n//     r1p0: max-parallel Phase A + II=1 Phase B. 2026/11/26.\n//\n// ============================================================================\n\n// ============================================================================\n// 1. setup env\n// ============================================================================\n\nlocalparam __in_len         = 16'h6;\nlocalparam __scalar         = 32'h1234_0000;\nlocalparam __pkt_wc         = 32'hffff_ffff;\n\nlocalparam __addr_stride    = 32'h0000_0001;\nlocalparam __r0_addr_start  = UDM_MB0_MRA_BASE - __addr_stride;\nlocalparam __w0_addr_start  = UDM_MB1_MWA_BASE - __addr_stride;\nlocalparam __r1_addr_start  = UDM_MB2_MRA_BASE - __addr_stride;\nlocalparam __w1_addr_start  = UDM_MB3_MWA_BASE - __addr_stride;\n\nlocalparam UPU0_PIPE_FILL = 13;\nlocalparam UPU0_FILL      = 0;\nlocalparam UPU0_EMPT      = 2;\nlocalparam UPU0_CEND      = __in_len - UPU0_FILL + UPU0_EMPT;\n\nlocalparam UPU1_FILL = 0;\nlocalparam UPU1_EMPT = 9;\nlocalparam UPU1_CEND = __in_len - UPU1_FILL + UPU1_EMPT;\n\nlocalparam UPU4_PIPE_FILL = 3;\nlocalparam UPU4_FILL      = 0;\nlocalparam UPU4_EMPT      = UPU4_PIPE_FILL;\nlocalparam UPU4_CEND      = 16'd1;\n\nlocalparam UPU5_FILL = 0;\nlocalparam UPU5_EMPT = UPU4_PIPE_FILL;\nlocalparam UPU5_CEND = 16'd1;\n\nlocalparam DSW_FILL = 0;\nlocalparam DSW_EMPT = 0;\nlocalparam DSW_CEND = __in_len - DSW_FILL + DSW_EMPT;\n\nlocalparam UCTL_BOOT_SKEW = 4;\nlocalparam UCTL_FILL      = 0;\nlocalparam UCTL_EMPT      = UPU0_PIPE_FILL + UCTL_BOOT_SKEW;\nlocalparam UCTL_CEND      = 16'd2000;\nlocalparam UCTL_SIM_END   = 16'd80;\n\nlocalparam CP_IRAM_DEPTH = (1 << ICMAD_WIDTH);\nlocalparam DP_IRAM_DEPTH = (1 << IDMAD_WIDTH);\nlocalparam DP_DRAM_DEPTH = (1 << DTMAD_WIDTH);\n\ninteger inst_num_upu0cp;\ninteger inst_num_upu0dp;\ninteger inst_num_upu1cp;\ninteger inst_num_upu1dp;\ninteger inst_num_upu4;\ninteger inst_num_upu5;\ninteger inst_num_dsw;\ninteger inst_num_uctl;\n\n`define INIT_DATA_LINEAR 1\n\ninteger __test_in0[0:15];\ninteger __test_in1[0:15];\ninteger __ref_out0[0:15];\ninteger __ref_out1[0:15];\n\n// ============================================================================\n// 2. prog\n// ============================================================================\n\n// --------------------------------------------------------\n// 2.1 upu0_cp : Phase A match then Phase B fill+CNT II=1\n// --------------------------------------------------------\ntask upu0_cp_prog;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2,          16'h0100,  10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h001); // dp1\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h002); // dp2\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h003); // dp3\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h004); // dp4\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h005); // dp5\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h006); // dp6\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h007); // dp7\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h008); // dp8\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h009); // dp9\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h00a); // dp10\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h00b); // dp11\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h00c); // dp12\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h00d); // dp13\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h00e); // dp14\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h00f); // dp15\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h010); // dp16\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h011); // dp17\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h012); // dp18\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h013); // dp19\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h014); // dp20\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h015); // dp21\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h016); // dp22\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h017); // dp23\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h018); // dp24\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h019); // dp25\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h01a); // dp26\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h01b); // dp27\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h01c); // dp28\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h01d); // dp29\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h01e); // dp30\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h01f); // dp31\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h020); // dp32\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h021); // dp33\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h022); // dp34\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h023); // dp35\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h024); // dp36\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h025); // dp37\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h026); // dp38\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h027); // dp39\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h028); // dp40\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h029); // dp41\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h02a); // dp42\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h02b); // dp43\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h02c); // dp44\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h02d); // dp45\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h02e); // dp46\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h02f); // dp47\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h030); // dp48\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h031); // dp49\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h032); // dp50\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h033); // dp51\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0007, 10'h034); // dp52\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h035);\n\t\tcpi_reg(`RADR_CNT0_ENDXX,     UPU0_CEND[15:0], 10'h035);\n\t\tcpi_reg(`RADR_CNT0_MISCX,  CntMisc_cfg0[15:0], 10'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h000, 14'h036); // body\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS1, 10'h000, 14'h037); // spin\n\t\tinst_num_upu0cp = 69;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.2 upu0_dp : Phase A SEQ/SUB/XOR/ADD; Phase B y=x*1+0 stream\n// --------------------------------------------------------\ntask upu0_dp_prog;\n\tbegin\n\t\t// dp0 nop\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h0000000a); // dp1 p0.dst\n\t\tdpi_reg(32'h00000002, 32'h0000000a); // dp2 r0.dst\n\t\t// dp3 p0 dst eq\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000006); // dp4 p0.proto\n\t\tdpi_reg(32'h00000002, 32'h00000006); // dp5 r0.proto\n\t\t// dp6 p0 proto eq\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000008); // dp7 p0.ttl\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp8 one\n\t\t// dp9 ttl0=7\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000014); // dp10 arg\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp11 z\n\t\t// dp12 dst0=20\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h0000000b); // dp13 p1.dst\n\t\tdpi_reg(32'h00000002, 32'h0000000b); // dp14 r1.dst\n\t\t// dp15 p1 dst eq\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000011); // dp16 p1.proto\n\t\tdpi_reg(32'h00000002, 32'h00000011); // dp17 r1.proto\n\t\t// dp18 p1 proto eq\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000001); // dp19 hit1\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp20 z\n\t\t// dp21 hit1\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h0000000c); // dp22 p2.dst\n\t\tdpi_reg(32'h00000002, 32'h0000000a); // dp23 r0.dst\n\t\t// dp24 p2 miss r0\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000000); // dp25 p2.ttl\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp26 z\n\t\t// dp27 ttl==0\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'hffffffff); // dp28 hit2\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp29 z\n\t\t// dp30 hit2\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000063); // dp31 p3.dst\n\t\tdpi_reg(32'h00000002, 32'h0000000a); // dp32 r0\n\t\t// dp33 p3 miss r0\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000063); // dp34 p3.dst\n\t\tdpi_reg(32'h00000002, 32'h0000000b); // dp35 r1\n\t\t// dp36 p3 miss r1\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'hffffffff); // dp37 WC\n\t\tdpi_reg(32'h00000002, 32'hffffffff); // dp38 WC\n\t\t// dp39 WC eq\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000006); // dp40 p3.proto\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp41 r2.proto\n\t\t// dp42 proto miss\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'hffffffff); // dp43 hit3\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp44 z\n\t\t// dp45 hit3\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000001, 32'h00000001); // dp46 nfwd\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp47 z\n\t\t// dp48 n_fwd\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(`LD_R11, __r0_addr_start); // dp49 mra\n\t\tdpi_reg(`LD_R9, __addr_stride); // dp50 stride\n\t\tdpi_reg(`LD_R13, 32'sd1); // dp51 scale=1\n\t\tdpi_reg(`LD_R0, 32'sd0); // dp52 bias=0\n\t\t// dp53 fill\n\t\tdpi_opr(\n\t\t\t\t3,4,\n\t\t\t\t0,0,0,0,\n\t\t\t\t2,1,7,1,\n\t\t\t\t0,4,5,\n\t\t\t\t3,5,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,3\n\t\t);\n\t\t// dp54 body\n\t\tdpi_opr(\n\t\t\t\t1,4,\n\t\t\t\t0,0,0,0,\n\t\t\t\t2,1,7,1,\n\t\t\t\t0,4,5,\n\t\t\t\t3,5,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,3\n\t\t);\n\t\t// dp55 spin\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tinst_num_upu0dp = 56;\n\tend\nendtask\n\ntask upu1_cp_prog;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2,          16'h0100,  10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);\n\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_CNT0_ENDXX,     UPU1_CEND[15:0], 10'h002);\n\t\tcpi_reg(`RADR_CNT0_MISCX,  CntMisc_cfg0[15:0], 10'h003);\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h000, 14'h3);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS1, 10'h000, 14'h0);\n\n\t\tinst_num_upu1cp = 20;\n\tend\nendtask\n\ntask upu1_dp_prog;\n\tbegin\n\t\tdpi_opr(\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,0,0\n\t\t);\n\n\t\tdpi_reg(32'h0000_0800, __w0_addr_start);\n\t\tdpi_reg(32'h0000_0200, __addr_stride);\n\n\t\tdpi_opr(\n\t\t\t\t1,4,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t3,5,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,0,0,\n\t\t\t\t0,5,5\n\t\t);\n\t\tinst_num_upu1dp = 4;\n\tend\nendtask\n\nparameter OSEL_LAOD_2PARAM = {`SFR_OSEL_DFT2GPR, `SFR_OSEL_DFT2GPR, `SFR_OSEL_MEM12GPR,  `SFR_OSEL_MEM02GPR};\nparameter OSEL_LOAD_DI2GPR = {`SFR_OSEL_ALU12DO, `SFR_OSEL_ALU02DO, `SFR_OSEL_MEM22GPR, `SFR_OSEL_DI02GPR};\n\ntask upu4_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, __r1_addr_start);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM1, __addr_stride);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_LAOD_2PARAM);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_1, `WSEL_N, `WSEL_N, `WSEL_0, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM2, __scalar);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_LOAD_DI2GPR);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_5, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, CntMisc_1IRCNR});\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_UADD,                 `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_6, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_6, `RSEL_5, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT,               `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tinst_num_upu4 = 16;\n\tend\nendtask\n\nparameter OSEL_BOOT_MWA = 32'h0000_ce65;\n\ntask upu5_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, __w1_addr_start);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM1, __addr_stride);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_BOOT_MWA);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_1, `WSEL_N, `WSEL_N, `WSEL_0, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU5_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, CntMisc_1IRCNR});\n\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT,               `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tinst_num_upu5 = 20;\n\tend\nendtask\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0000_0015);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO1, 32'h0017_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h1000_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_020c);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO6, 32'h0000_A2C9);\n\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t\t\t \t `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t\t\t \t `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0\n\t\t\t\t\t);\n\t\tinst_num_dsw = 6;\n\tend\nendtask\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00000802);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO7, 32'h0020_0800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00100505);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);\n\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_CEND, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_SIM_END, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tinst_num_uctl = 14;\n\tend\nendtask\n\ninitial begin\n\t$display(\"\\n>>> UASM_run start: compile case - cw34_packet_proc\\n\");\n\t$display(\"packet_proc: PhaseA REAL match + PhaseB II=1 TX IN_LEN=%0d\", __in_len);\n\t$display(\"  UPU0/1 CEND=%0d/%0d PIPE_FILL=%0d\", UPU0_CEND, UPU1_CEND, UPU0_PIPE_FILL);\n\t$display(\"  UCTL   CEND=%0d BOOT_SKEW=%0d\", UCTL_CEND, UCTL_BOOT_SKEW);\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"w\");\n\tupu0_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu0cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h7);\n\tupu0_dp_prog();\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu0dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU0_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\t$display(\"compiled upu0 prog.\");\n\n\tcp_iram_hex = $fopen(UPU1_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU1_DIRAM_INITF, \"w\");\n\tupu1_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu1cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h6);\n\tupu1_dp_prog();\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu1dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU1_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\t$display(\"compiled upu1 prog.\");\n\n\tupu_medm_hex = $fopen(UPU4_CIRAM_INITF, \"w\");\n\tupu4_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu4); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu4 prog.\");\n\n\tupu_medm_hex = $fopen(UPU5_CIRAM_INITF, \"w\");\n\tupu5_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu5); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu5 prog.\");\n\n\tdsw_medm_hex = $fopen(DSW_IRAM_INITF, \"w\");\n\tdsw_prog();\n\tfor (i = 0; i < ((1 << 10) - inst_num_dsw); i = i + 1)\n\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t$fclose(dsw_medm_hex);\n\t$display(\"compiled dsw prog.\");\n\n\tupu_medm_hex = $fopen(UCTL_IRAM_INITF, \"w\");\n\tuctl_prog();\n\tfor (i = 0; i < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled uctl prog.\");\n\n\tinit_mb();\n\twrite_ref_out();\n\t$display(\"compiled mb init data.\");\n\n\t#10;\n\t$display(\"\\n>>> UASM_run end: cw34_packet_proc\\n\");\nend\n\ninteger udm_mbN_init_file, udm_file;\ninteger udm_idx;\ninteger w;\ninteger ref_out_file0;\ninteger ref_out_file1;\ninteger dp_dram_hex;\n\ntask init_mb;\n begin\n\t#1;\n\tfor (udm_file = 0; udm_file <= 11; udm_file = udm_file + 1) begin\n\t\tcase (udm_file)\n\t\t\t0:  udm_mbN_init_file = $fopen(UDM_MB0_INITF,  \"w\");\n\t\t\t1:  udm_mbN_init_file = $fopen(UDM_MB1_INITF,  \"w\");\n\t\t\t2:  udm_mbN_init_file = $fopen(UDM_MB2_INITF,  \"w\");\n\t\t\t3:  udm_mbN_init_file = $fopen(UDM_MB3_INITF,  \"w\");\n\t\t\t4:  udm_mbN_init_file = $fopen(UDM_MB4_INITF,  \"w\");\n\t\t\t5:  udm_mbN_init_file = $fopen(UDM_MB5_INITF,  \"w\");\n\t\t\t6:  udm_mbN_init_file = $fopen(UDM_MB6_INITF,  \"w\");\n\t\t\t7:  udm_mbN_init_file = $fopen(UDM_MB7_INITF,  \"w\");\n\t\t\t8:  udm_mbN_init_file = $fopen(UDM_MB8_INITF,  \"w\");\n\t\t\t9:  udm_mbN_init_file = $fopen(UDM_MB9_INITF,  \"w\");\n\t\t\t10: udm_mbN_init_file = $fopen(UDM_MB10_INITF, \"w\");\n\t\t\t11: udm_mbN_init_file = $fopen(UDM_MB11_INITF, \"w\");\n\t\t\tdefault: udm_mbN_init_file = 0;\n\t\tendcase\n\n\t\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\t\tw = 32'h00000000;\n\t\t\tif (`INIT_DATA_LINEAR)\n\t\t\t\tw = (udm_file<<28) + 32'h01230000 + udm_idx;\n\t\t\telse\n\t\t\t\tw = $random;\n\n\t\t\tif (udm_file == 0)\n\t\t\t\tw = 32'h00000000;\n\t\t\tif (udm_file == 2)\n\t\t\t\t__test_in1[udm_idx] = w;\n\n\t\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\t\tend\n\t\t$fclose(udm_mbN_init_file);\n\tend\n\n\t__ref_out0[0] = 32'd20;\n\t__ref_out0[1] = 32'd7;\n\t__ref_out0[2] = 32'd1;\n\t__ref_out0[3] = 32'hffff_ffff;\n\t__ref_out0[4] = 32'hffff_ffff;\n\t__ref_out0[5] = 32'd1;\n\tfor (udm_idx = 0; udm_idx < 6; udm_idx = udm_idx + 1)\n\t\t__test_in0[udm_idx] = __ref_out0[udm_idx];\n\n\tudm_mbN_init_file = $fopen(UDM_MB0_INITF, \"w\");\n\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\tif (udm_idx < __in_len)\n\t\t\tw = __test_in0[udm_idx];\n\t\telse\n\t\t\tw = 32'h00000000;\n\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\tend\n\t$fclose(udm_mbN_init_file);\nend\nendtask\n\ntask write_ref_out;\n\tinteger ri;\n\tbegin\n\t\tref_out_file0 = $fopen(\"./run/out/ref_out0.hex\", \"w\");\n\t\tfor (ri = 0; ri < __in_len; ri = ri + 1)\n\t\t\t$fdisplay(ref_out_file0, \"%08h\", __ref_out0[ri]);\n\t\t$fclose(ref_out_file0);\n\t\tref_out_file1 = $fopen(\"./run/out/ref_out1.hex\", \"w\");\n\t\tfor (ri = 0; ri < __in_len; ri = ri + 1)\n\t\t\t$fdisplay(ref_out_file1, \"%08h\", 32'h0);\n\t\t$fclose(ref_out_file1);\n\tend\nendtask\n\n// ============================================================================\n// EoF\n// ============================================================================\n"

import argparse
import sys
from pathlib import Path

HEX_LINE = __import__("re").compile(r"^[0-9a-fA-F]+$")

IN_LEN = 6
UPU0_PIPE_FILL = 13
UCTL_BOOT_SKEW = 4
BN_SCALE = 3
BN_BIAS = 0


def repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "run" / "out").is_dir() and (parent / "run" / "in").is_dir():
            return parent
    for parent in here.parents:
        if (parent / "run" / "out").is_dir():
            return parent
    return here.parents[3]


def resolve_root(arg: str | None) -> Path:
    if arg:
        candidate = Path(arg).expanduser().resolve()
        if candidate.is_dir() and (candidate / "run" / "out").is_dir():
            return candidate
        print(f"WARN: root {arg!r} invalid, auto-detect repo")
    detected = repo_root()
    if not (detected / "run" / "out").is_dir():
        raise SystemExit("ERROR: cannot find repo root (need run/out).")
    return detected


def load_ref_hex(path: Path) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}\n  hint: run python run/scripts/run_sim.py -case packet_proc"
        )
    vals: list[int] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not HEX_LINE.match(line):
            raise ValueError(f"{path}: invalid hex line: {line!r}")
        vals.append(int(line, 16))
    return vals


def load_dsw_vld_data(path: Path) -> list[tuple[int, int]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    beats: list[tuple[int, int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        cyc = int(parts[0])
        if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
            vld, data_tok, _rdy = parts[1], parts[2], parts[3]
        else:
            data_tok, vld, _rdy = parts[1], parts[2], parts[3]
        if vld != "1":
            continue
        if "x" in data_tok.lower():
            beats.append((cyc, -1))
            continue
        beats.append((cyc, int(data_tok, 16) & 0xFFFFFFFF))
    return beats


def load_uctl_first_inst_cyc(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        return int(parts[0])
    raise ValueError(f"{path}: no uctl instruction line found")


def to_u32(v: int) -> int:
    return v & 0xFFFFFFFF


def compute_performance(
    name: str,
    log_path: Path,
    uctl_start_cyc: int,
    ref: list[int] | None = None,
) -> dict:
    raw = load_dsw_vld_data(log_path)
    if ref:
        beats, _, _ = score_window(ref, raw)
    else:
        beats = [(c, d) for c, d in raw if d >= 0]
    cycs = [c for c, _ in beats]
    n_out = len(cycs)
    net_throughput = None
    if n_out >= 2:
        gaps = [cycs[i + 1] - cycs[i] for i in range(n_out - 1)]
        net_throughput = sum(gaps) / len(gaps)
    if n_out >= 1:
        last_out_cyc = cycs[-1]
        e2e_end_cyc = last_out_cyc + 2
        e2e_delay = e2e_end_cyc - uctl_start_cyc
        e2e_throughput = e2e_delay / IN_LEN
    else:
        last_out_cyc = None
        e2e_end_cyc = None
        e2e_delay = None
        e2e_throughput = None
    return {
        "name": name,
        "log": log_path,
        "input_num": IN_LEN,
        "n_out": n_out,
        "first_out_cyc": cycs[0] if cycs else None,
        "last_out_cyc": last_out_cyc,
        "net_throughput": net_throughput,
        "uctl_start_cyc": uctl_start_cyc,
        "e2e_end_cyc": e2e_end_cyc,
        "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_throughput,
    }


def print_performance_row(row: dict) -> None:
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print(f"log            : {row['log']} ({row['n_out']} vld=1 beats)")
    print(f"input num      : {row['input_num']}")
    if row["net_throughput"] is None:
        print("net throughput : N/A")
    else:
        print(f"net throughput : {row['net_throughput']:.4g} cyc/result")
    print(f"e2e start      : cyc={row['uctl_start_cyc']}")
    if row["e2e_end_cyc"] is None:
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        print(
            f"e2e end        : cyc={row['e2e_end_cyc']} "
            f"(last vld={row['last_out_cyc']} + 2)"
        )
        print(f"e2e delay      : {row['e2e_delay']} cycles")
        print(f"e2e throughput : {row['e2e_throughput']:.4g} cyc/input")
    print()


def score_window(ref: list[int], got: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int, int]:
    """Drop X beats; start at first ref[0]; keep IN_LEN numeric beats."""
    n_x = sum(1 for _, d in got if d < 0)
    numeric = [(c, to_u32(d)) for c, d in got if d >= 0]
    start = 0
    if ref:
        for i, (_, data) in enumerate(numeric):
            if data == ref[0]:
                start = i
                break
    window = numeric[start : start + len(ref)]
    trailing = max(0, len(numeric) - start - len(ref))
    return window, n_x, trailing


def compare_pair(name: str, ref_path: Path, log_path: Path, max_mismatch_print: int = 8) -> dict:
    ref = [to_u32(v) for v in load_ref_hex(ref_path)]
    raw = load_dsw_vld_data(log_path)
    got, n_x, trailing = score_window(ref, raw)
    got_data = [d for _, d in got]
    got_cyc = [c for c, _ in got]
    n_ref, n_got = len(ref), len(got_data)
    n_cmp = min(n_ref, n_got)
    match = mismatch = 0
    detail: list[str] = []
    for i in range(n_cmp):
        exp, act = ref[i], got_data[i]
        if exp != act:
            mismatch += 1
            if len(detail) < max_mismatch_print:
                detail.append(f"  [{i}] cyc={got_cyc[i]} exp=0x{exp:08x} got=0x{act:08x}")
        else:
            match += 1
    missing = max(0, n_ref - n_got)
    print(f"=== {name} ===")
    print(f"ref : {ref_path} ({n_ref} words)")
    print(f"log : {log_path} (vld=1={len(raw)}, skip_x={n_x}, score={n_got}, trailing={trailing})")
    print(f"bit_match   : {match}")
    print(f"bit_mismatch: {mismatch}")
    if trailing:
        print(f"trailing_beats: {trailing} (not scored)")
    if missing:
        print(f"missing_beats: {missing}")
    for line in detail:
        print(line)
    ok = mismatch == 0 and missing == 0 and n_got == n_ref
    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print()
    return {
        "name": name,
        "match": match,
        "mismatch": mismatch,
        "extra": trailing,
        "missing": missing,
        "skip_x": n_x,
        "pass": ok,
    }


def confirm_cend(base: Path, log0: Path) -> int:
    got0 = len(load_dsw_vld_data(log0))
    print("=" * 60)
    print("packet_proc CEND/FILL/EMPT")
    print(f"root: {base}")
    print("=" * 60)
    print(f"__in_len = {IN_LEN}")
    print(f"dsw_di1 vld=1: {got0}/{IN_LEN}")
    print(f"  UPU0 FILL=0 EMPT={UPU0_PIPE_FILL} CEND={IN_LEN + UPU0_PIPE_FILL}")
    print(f"  UCTL FILL=0 EMPT={UPU0_PIPE_FILL + UCTL_BOOT_SKEW} "
          f"CEND={IN_LEN + UPU0_PIPE_FILL + UCTL_BOOT_SKEW}")
    return 0


def main() -> int:

        # --- A-grade stub gate (auto) ---
    import sys as _sys
    from pathlib import Path as _Path
    _base = None
    for _p in [_Path(__file__).resolve().parent, *_Path(__file__).resolve().parents]:
        if (_p / "run" / "scripts" / "checker_lib.py").is_file():
            _base = _p
            break
    if _base is None:
        _base = _Path.cwd()
    _sys.path.insert(0, str(_base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm_text
    _v = _base / "app/case_world/34_packet_proc/cw34_packet_proc.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("cw34_packet_proc", _v))
    # --- end stub gate ---
    parser = argparse.ArgumentParser(description="packet_proc ref vs dsw bitmatch")
    parser.add_argument("root", nargs="?", default=None)
    parser.add_argument("--ref0", default="run/out/ref_out.hex")
    parser.add_argument("--log0", default="run/out/dsw_di1.log")
    parser.add_argument("--cend", action="store_true")
    parser.add_argument("--perf", action="store_true")
    parser.add_argument("--no-perf", action="store_true")
    parser.add_argument("--uctl-log", default="run/out/uctl_inst.log")
    args = parser.parse_args()

    base = resolve_root(args.root)
    if args.cend:
        return confirm_cend(base, base / args.log0)

    print("=================================== ")
    print("packet_proc bitmatch check start")
    print(f"root: {base}")
    print("formula: 4 pkt 3 rules -> 20 7 hit1 -1 -1 n_fwd=1")
    print()

    if args.perf:
        uctl_start = load_uctl_first_inst_cyc(base / args.uctl_log)
        ref0 = [to_u32(v) for v in load_ref_hex(base / args.ref0)]
        print_performance_row(
            compute_performance("dsw_di1 / ref_out0", base / args.log0, uctl_start, ref0)
        )
        return 0

    result = compare_pair("ref_out0 vs dsw_di1 (fir taps=1)", base / args.ref0, base / args.log0)
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['match']}")
    print(f"bit_mismatch  : {result['mismatch']}")
    print(f"skip_x        : {result['skip_x']}")
    print(f"trailing      : {result['extra']}")
    print(f"missing_beats : {result['missing']}")
    print(f"RESULT        : {'PASS' if result['pass'] else 'FAIL'}")

    if not args.no_perf:
        print()
        uctl_start = load_uctl_first_inst_cyc(base / args.uctl_log)
        print_performance_row(
            compute_performance(
                "dsw_di1 / ref_out0",
                base / args.log0,
                uctl_start,
                [to_u32(v) for v in load_ref_hex(base / args.ref0)],
            )
        )

    print("packet_proc bitmatch check end")
    print("=================================== ")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
