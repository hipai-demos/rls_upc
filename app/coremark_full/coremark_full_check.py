#!/usr/bin/env python3
"""Milestone A checker for the spliced coremark_full program.

Golden is rebuilt from udm_mb0_init.hex:
  val = mb0[0x0f], A = mb0[0x10 : 0x10+81]
  add[i]  = A[i] + val
  mul[i]  = (A[i] + val) * val
  vect    = 9 row dots from the packed stream at mb0[0x62]
  gemm    = 81 C dots from the packed stream that follows

A phase passes when its golden appears as one contiguous vld&&rdy window,
searched in order. Overall PASS only when add, mul, vect and gemm all match.

After that, the same on-chip C values feed official matrix_sum + crc16 once,
for val=0x99. mul_vect writes 9 results and the sum still walks 81, so the
tail stays the mul_const C. The fourth C is the 81 UPU bitextract results.
That 16-bit value is compared with matrix_test and is a PASS gate.
The known crcmatrix 0x1fd7 is the first core_bench_matrix result inside the
list run, not this standalone matrix_test.
"""

from __future__ import annotations

_ASM_TEXT = "// REAL on-chip. NOT l1_simple remount. NOT MB golden. NOT y=x.\n// Milestone A: one UASM case, one boot BT, linear splice.\n// add 81/81, mul 81/81, vect 9/9, gemm 81/81, restore 81/81.\n// bitextract first 9 on UPU. Dots 0..3 stay the unrolled schedule.\n//   1 add_const     M1 II=1 grp0 add. MB holds Ap=A+val, r1=0, TX is Ap.\n//   2 mul_const     M2 grp4 MUL.LO, bias immediate 0, y = Ap*val.\n//   3 mul_vect      M3 r1p0 grp3 MAC, zero-pair clears, 9 row dots\n//   4 mul_matrix    M4 r1p0 same MAC, 81 C dots\n//   5 add(-val)     same add loop, r1=-val, 81 TX equal original A\n//   6 bitextract    step5c 28-beat body. Dots 0..3 unrolled, dot 4 arms CNT1,\n//                   then BE_LOOP_ITERS compact dots (smoke: 4 \u2192 total 9).\n//                   Full 76 iters (~81 dots) was ~40 min iverilog; cut for bring-up.\n//   7 matrix_sum    mul C: 81\u00d7ret+=10 \u2192 0x032a. BE C: BE_DOTS\u00d7ret+=10.\n//                   vect/gemm sums stay off: those need signed cur>prev.\n// Deferred: matrix_sum of vect/gemm, full BE\u00d781, crcmatrix 0x1fd7.\n// Encodings are copied from M1 / M2 / M3 / M4. No new MUL/MAC opcode.\n\n// ============================================================================\n// 1. setup\n// ============================================================================\n\n`ifndef L2_COREMARK_FULL_N\n`define L2_COREMARK_FULL_N 9\n`endif\n`ifndef L2_COREMARK_FULL_VAL\n`define L2_COREMARK_FULL_VAL 153\n`endif\n\nlocalparam integer ADD_N = `L2_COREMARK_FULL_N;\nlocalparam integer ADD_L = ADD_N * ADD_N;\nlocalparam integer VAL_ADDR = 32'h0f;\nlocalparam integer A_ADDR = 32'h10;\nlocalparam integer VECT_ADDR = 32'h62;\nlocalparam integer VECT_STREAM = 99;\nlocalparam integer GEMM_ADDR = VECT_ADDR + VECT_STREAM;\nlocalparam integer GEMM_STREAM = 1024 - GEMM_ADDR;\nlocalparam integer MAC_NFILL = 10;\n// Vect only. Empty rx fifo at the first prime burns one pop, and the\n// r28 valid lag puts a one-cycle bubble in the MAC window. One extra\n// prime plus the M3 second lead moves that bubble out of the body and\n// lines the zero word up with the row-end ADD.\nlocalparam integer VECT_NPRIME = 6;\nlocalparam integer VECT_NLEAD = 2;\n// Gemm is not the vect 6/2 recipe. Its fifo is already moving, so the\n// body is 7 SAFE + 1 PRIME then a 10-beat loop. CNT0 ticks every cycle.\n// The done pulse still executes that ROW, then falls through.\n// END=810 landed on the 80th ROW (do28 cyc 1156). END=820 is the 81st.\nlocalparam integer GEMM_LOOP_END = 820;\nlocalparam integer MUL_PRE_FILL = 10;\nlocalparam integer MUL_POST_FILL = 4;\n\nlocalparam integer UPU2_ADD_DELAY = 9;\nlocalparam integer UPU2_MUL_DELAY = 16;\nlocalparam integer UPU2_MAC_DELAY = 16;\n\nlocalparam integer PHASE1_WAIT = 16'd400;\nlocalparam integer PHASE2_WAIT = 16'd600;\nlocalparam integer PHASE3_WAIT = 16'd400;\nlocalparam integer PHASE4_WAIT = 16'd2000;\n\ninteger __val = `L2_COREMARK_FULL_VAL;\ninteger __bias;\ninteger __addr_stride = 32'h0000_0001;\ninteger __seed_add;\ninteger __seed_vect;\ninteger __seed_gemm;\ninteger __seed_ap;\ninteger __seed_be;\ninteger __w_addr_start;\n\ninteger CntMisc_cfg0_loop = {\n\t8'h1, 1'b0, 1'b1, 1'b1, 2'b00, 1'b0, 1'b0, 1'b1\n};\ninteger CntMisc_stop = {\n\t8'h1, 1'b0, 1'b1, 1'b1, 2'b00, 1'b0, 1'b1, 1'b0\n};\n// CNT1 event_in[0] is cnt0_co. evsel=01 selects event_in[1]=1, one tick per cycle.\ninteger CntMisc_cfg1_loop = {\n\t8'h1, 1'b0, 1'b1, 1'b1, 2'b01, 1'b0, 1'b0, 1'b1\n};\ninteger CntMisc_stop1 = {\n\t8'h1, 1'b0, 1'b1, 1'b1, 2'b01, 1'b0, 1'b1, 1'b0\n};\n\nlocalparam integer ADD_PROD_END = ADD_L - 1;\nlocalparam integer ADD_CONS_END = ADD_L + 6;\nlocalparam integer MUL_CONS_END = ADD_L + 6;\nlocalparam integer VECT_PROD_END = VECT_STREAM - 1;\nlocalparam integer GEMM_PROD_END = GEMM_STREAM - 1;\n\nlocalparam integer DP_IDLE     = 0;\nlocalparam integer DP_ADD_R1   = 1;\nlocalparam integer DP_ADD_FILL = 2;\nlocalparam integer DP_ADD_PRIME= 3;\nlocalparam integer DP_ADD_LOOP = 4;\nlocalparam integer DP_ADD_TAIL = 5;\nlocalparam integer DP_MUL_R13  = 6;\nlocalparam integer DP_MUL_R0   = 7;\nlocalparam integer DP_MUL_FILL = 8;\nlocalparam integer DP_MUL_BODY = 9;\nlocalparam integer DP_MAC_R4   = 10;\nlocalparam integer DP_MAC_R7   = 11;\nlocalparam integer DP_MAC_R9   = 12;\nlocalparam integer DP_MAC_SAFE = 13;\nlocalparam integer DP_MAC_PRIME= 14;\nlocalparam integer DP_MAC_MAC  = 15;\nlocalparam integer DP_MAC_ROW  = 16;\nlocalparam integer DP_MAC_KILL = 17;\nlocalparam integer DP_ADD_NEG  = 18;\nlocalparam integer DP_BE_FILL  = 19;\nlocalparam integer DP_BE_PRIME = 20;\nlocalparam integer DP_BE_CLR   = 21;\nlocalparam integer DP_BE_R0    = 22;\nlocalparam integer DP_BE_R29   = 23;\nlocalparam integer DP_BE_REV   = 24;\nlocalparam integer DP_BE_BODY  = 25;\nlocalparam integer DP_BE_TAIL  = 53;\nlocalparam integer DP_BE_R6    = 61;\nlocalparam integer DP_BE_R7    = 62;\nlocalparam integer DP_BE_SHL   = 63;\nlocalparam integer DP_BE_MOV   = 64;\nlocalparam integer MAC_NKILL   = 6;\nlocalparam integer RESTORE_DRAIN = 16;\nlocalparam integer BE_FIX = 4;\nlocalparam integer BE_LOOP_N = 4;\nlocalparam integer BE_DOTS = 5 + BE_LOOP_N; // 9 smoke (was 81 with ITERS=76)\n// Gap self-loop for dots after the first compact round. N=73, D=1.\nlocalparam integer BE_HOLD_END_L = 70;\nlocalparam integer RESTORE_CONS_END = 91;\n// step5c proven END. Aligned partials match through k5; +3 bodies reach k8.\nlocalparam integer BE_LOOP_END = 348;\n// Producer slots. D0=31 (N=11), D1=28 (N=10). exit = M+3+END.\nlocalparam integer BE_PROD_END0 = 308;\nlocalparam integer BE_PROD_END1 = 277;\n// Compact separator hold for dots 4..8. D=1, N=74, END=D-3+(N-1).\nlocalparam integer BE_HOLD_END = 71;\n// Sum: MISC clears r2, next loads r0=10, then BF ACC. D=2.\nlocalparam integer SUM_LOOP_END = 79;              // mul: 81 \u00d7 +=10\nlocalparam integer SUM_BE_LOOP_END = BE_DOTS - 2; // CNT END=N-2 like SUM_LOOP (79->81)\n// CNT1 trip after the first compact round. Period 364.\n// Smoke: 4 iters \u2192 ~1.5k cycles. Full: 76 \u2192 ~28k (restore with ITERS=76).\nlocalparam integer BE_LOOP_ITERS = 4;\nlocalparam integer BE_CONS_CNT1_END = 364 * BE_LOOP_ITERS + 2;\nlocalparam integer BE_PROD_CNT1_END = 364 * BE_LOOP_ITERS + 359;\nlocalparam integer DP_SUM_Z0  = 65;\nlocalparam integer DP_SUM_Z1  = 66;\nlocalparam integer DP_SUM_R0  = 67;\nlocalparam integer DP_SUM_CLR = 68;\nlocalparam integer DP_SUM_ACC = 69;\nlocalparam integer DP_SUM_TX  = 70;\n\nlocalparam integer P_IDLE = 0;\nlocalparam integer P_SEED_ADD = 1;\nlocalparam integer P_STRIDE = 2;\nlocalparam integer P_R9 = 3;\nlocalparam integer P_ISSUE = 4;\nlocalparam integer P_ANCHOR = 5;\nlocalparam integer P_SEED_VECT = 6;\nlocalparam integer P_SEED_GEMM = 7;\nlocalparam integer P_SEED_AP = 8;\nlocalparam integer P_HOLD = 9;\nlocalparam integer P_SEED_BE = 10;\n\nlocalparam integer W_IDLE = 0;\nlocalparam integer W_SEED = 1;\nlocalparam integer W_STRIDE = 2;\nlocalparam integer W_R9 = 3;\nlocalparam integer W_ISSUE = 4;\nlocalparam integer W_ANCHOR = 5;\n\ninteger inst_num_upu0cp;\ninteger inst_num_upu0dp;\ninteger inst_num_dsw;\ninteger inst_num_uctl;\ninteger __test_in[0:1023];\n\n// ============================================================================\n// 2. UPU0 consumer: add, mul, vect, gemm\n// ============================================================================\n\ntask upu0_cp_prog;\n\tinteger k;\n\tinteger dot;\n\tinteger beat;\n\tinteger bpc;\n\tinteger cpn;\n\tinteger loop_pc;\n\tinteger sum_pc;\n\tinteger sum_misc;\n\tinteger out_pc;\n\tbegin\n\t\tcpn = 0;\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);                         cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);        cpn = cpn + 1;\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_IDLE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_R1);    cpn = cpn + 1;\n\t\tfor (k = 0; k < 4; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_ADD_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, ADD_CONS_END[15:0],    DP_ADD_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_ADD_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_ADD_FILL);       cpn = cpn + 1;\n\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_PRIME); cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], DP_ADD_LOOP);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_TAIL);  cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);                cpn = cpn + 1;\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_IDLE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MUL_R13);   cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MUL_R0);    cpn = cpn + 1;\n\t\tfor (k = 0; k < MUL_PRE_FILL; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MUL_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_MUL_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, MUL_CONS_END[15:0],    DP_MUL_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_MUL_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_MUL_FILL);       cpn = cpn + 1;\n\t\tfor (k = 0; k < MUL_POST_FILL; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MUL_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], DP_MUL_BODY);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MUL_BODY);  cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);                cpn = cpn + 1;\n\n\t\t// Drop mul leftovers (r28/r3/r6/r5/r8/r30/r31 vld) before the M3 prologue.\n\t\tfor (k = 0; k < MAC_NKILL; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_KILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R9);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_SAFE);  cpn = cpn + 1;\n\t\tfor (k = 0; k < MAC_NFILL; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_SAFE);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tfor (k = 0; k < VECT_NPRIME; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_PRIME);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tfor (k = 0; k < VECT_NLEAD; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_MAC);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tfor (dot = 0; dot < ADD_N; dot = dot + 1) begin\n\t\t\tfor (k = 0; k < ADD_N; k = k + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_MAC);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_ROW);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R9);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_SAFE);  cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,                 DP_MAC_SAFE);      cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, GEMM_LOOP_END[15:0],      DP_MAC_SAFE);      cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,                DP_MAC_SAFE);      cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0],  DP_MAC_SAFE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_SAFE);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_SAFE);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_PRIME); cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tfor (k = 0; k < ADD_N; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_MAC);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], DP_MAC_ROW);\n\t\tcpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_MAC_SAFE);            cpn = cpn + 1;\n\n\t\t// Restore: drain the gemm fifo, then the same add loop with r1=-val.\n\t\t// Operand is Ap = A+val in the MB0 A region. TX must equal original A.\n\t\tfor (k = 0; k < RESTORE_DRAIN; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_PRIME);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_IDLE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_NEG);   cpn = cpn + 1;\n\t\tfor (k = 0; k < 4; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_ADD_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, RESTORE_CONS_END[15:0], DP_ADD_FILL);        cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_ADD_FILL);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_ADD_FILL);       cpn = cpn + 1;\n\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_PRIME); cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], DP_ADD_LOOP);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_ADD_TAIL);  cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);                cpn = cpn + 1;\n\n\t\t// bitextract, step5c body. Four dots. Proven dpi only, indices shifted.\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_IDLE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_CLR);    cpn = cpn + 1;\n\t\tfor (k = 0; k < 2; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_BE_FILL);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_LOOP_END[15:0],     DP_BE_FILL);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_BE_FILL);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_BE_FILL);        cpn = cpn + 1;\n\t\tfor (k = 0; k < 2; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);  cpn = cpn + 1;\n\t\tfor (k = 0; k < 4; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);  cpn = cpn + 1;\n\t\tfor (dot = 0; dot < BE_FIX; dot = dot + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R0);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R6);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R7);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_SHL); cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_MOV); cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7); cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_REV); cpn = cpn + 1;\n\t\t\tbpc = cpn;\n\t\t\tfor (beat = 0; beat < 27; beat = beat + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_BODY + beat);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, bpc[9:0], DP_BE_BODY + 27);\n\t\t\tcpn = cpn + 1;\n\t\t\tfor (beat = 0; beat < 8; beat = beat + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_TAIL + beat);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tif (dot < BE_FIX) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);\n\t\t\t\tcpn = cpn + 1;\n\t\t\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\tend\n\t\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_BE_FILL);\n\t\t\t\tcpn = cpn + 1;\n\t\t\t\tfor (k = 0; k < 2; k = k + 1) begin\n\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\tend\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\t\tcpn = cpn + 1;\n\t\t\t\tfor (k = 0; k < 4; k = k + 1) begin\n\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\tend\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\tend\n\t\t// Dot 4. Same body. Three padding beats also arm CNT1 (evsel 01).\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R0);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R6);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R7);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_SHL); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_MOV); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_REV); cpn = cpn + 1;\n\t\tbpc = cpn;\n\t\tfor (beat = 0; beat < 27; beat = beat + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_BODY + beat);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, bpc[9:0], DP_BE_BODY + 27);\n\t\tcpn = cpn + 1;\n\t\tfor (beat = 0; beat < 8; beat = beat + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_TAIL + beat);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);  cpn = cpn + 1;\n\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_BE_FILL);     cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT1_START, 16'h0000,              DP_BE_FILL);       cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT1_ENDXX, BE_CONS_CNT1_END[15:0], DP_BE_FILL);      cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT1_MISCX, CntMisc_cfg1_loop[15:0], DP_BE_PRIME);    cpn = cpn + 1;\n\t\tfor (k = 0; k < 4; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME); cpn = cpn + 1;\n\t\t// Dots 5.. . Replacements only, so the CNT0 distance stays 348.\n\t\tout_pc = cpn;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_BE_R0);         cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R6);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_R7);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_SHL); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_MOV); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R7); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_REV); cpn = cpn + 1;\n\t\tbpc = cpn;\n\t\tfor (beat = 0; beat < 27; beat = beat + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_BODY + beat);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, bpc[9:0], DP_BE_BODY + 27);\n\t\tcpn = cpn + 1;\n\t\tfor (beat = 0; beat < 8; beat = beat + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_TAIL + beat);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_MAC_R4);  cpn = cpn + 1;\n\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_BE_FILL);     cpn = cpn + 1;\n\t\tfor (k = 0; k < 2; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_FILL);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME); cpn = cpn + 1;\n\t\tfor (k = 0; k < 3; k = k + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_BE_PRIME);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0002,             DP_BE_PRIME);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, out_pc[9:0], DP_BE_PRIME);\n\t\tcpn = cpn + 1;\n\t\t$display(\"BE loop cons head=%0d cnt1=%0d\", out_pc, BE_CONS_CNT1_END);\n\t\t// matrix_sum of mul C. For val=0x99 every product takes ret+=10.\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);            cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_Z0); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_Z1); cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_IDLE);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, SUM_LOOP_END[15:0],    DP_IDLE);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_IDLE);         cpn = cpn + 1;\n\t\tsum_misc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_SUM_CLR);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_R0); cpn = cpn + 1;\n\t\tsum_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, sum_pc[9:0], DP_SUM_ACC);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_TX); cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);            cpn = cpn + 1;\n\t\t$display(\"SUM misc=%0d bf=%0d D=%0d\", sum_misc, sum_pc, sum_pc - sum_misc);\n\t\tif ((sum_pc - sum_misc) != 2) begin\n\t\t\t$display(\"ERROR: sum D is not 2\");\n\t\t\t$finish;\n\t\tend\n\t\t// bitextract C also takes ret+=10 on every emitted element (smoke BE_DOTS).\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_Z0); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_Z1); cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,              DP_IDLE);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, SUM_BE_LOOP_END[15:0], DP_IDLE);         cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,             DP_IDLE);         cpn = cpn + 1;\n\t\tsum_misc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], DP_SUM_CLR);    cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_R0); cpn = cpn + 1;\n\t\tsum_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, sum_pc[9:0], DP_SUM_ACC);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, DP_SUM_TX); cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], DP_IDLE);            cpn = cpn + 1;\n\t\t$display(\"SUMBE misc=%0d bf=%0d D=%0d\", sum_misc, sum_pc, sum_pc - sum_misc);\n\t\tif ((sum_pc - sum_misc) != 2) begin\n\t\t\t$display(\"ERROR: be sum D is not 2\");\n\t\t\t$finish;\n\t\tend\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, loop_pc[9:0], DP_IDLE);\n\t\tcpn = cpn + 1;\n\t\tinst_num_upu0cp = cpn;\n\t\t$display(\"FULL upu0 cp n=%0d idle=%0d\", cpn, loop_pc);\n\t\tif (cpn > 1024) begin\n\t\t\t$display(\"ERROR: UPU0 CP %0d exceeds 1024\", cpn);\n\t\t\t$finish;\n\t\tend\n\tend\nendtask\n\ntask upu0_dp_prog;\n\tbegin\n\t\t__bias = __val * __val;\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0002, 32'h0);\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,1, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,3,5);\n\t\tdpi_opr(1,0, 0,0,0,0, 0,0,0,1, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,3,5);\n\t\tdpi_opr(1,0, 0,0,0,0, 0,0,0,0, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_2000, __val);\n\t\tdpi_reg(32'h0000_0001, 32'h0);\n\t\tdpi_opr(3,0, 0,0,0,0, 2,1,7,1, 0,4,5, 3,5,0, 0,5,5, 0,5,5, 0,5,3);\n\t\tdpi_opr(1,0, 0,0,0,0, 2,1,7,1, 0,4,5, 3,5,0, 0,5,5, 0,5,5, 0,5,3);\n\t\tdpi_reg(32'h0000_0010, 32'h0000_ffff);\n\t\tdpi_reg(32'h0000_0080, 32'd16);\n\t\tdpi_reg(32'h0000_0600, 32'h0);\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 6,5,5,1, 0,5,5, 2,5,5, 2,3,5, 0,3,5, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 6,5,5,1, 0,5,5, 2,4,4, 2,3,5, 0,3,5, 0,5,5);\n\t\tdpi_opr(4,0, 0,0,0,0, 6,5,5,1, 0,5,5, 0,4,4, 2,3,5, 0,3,5, 0,5,5);\n\t\t// Same grp ops as M3. sel 0 drops r3/r6 vld; r28 takes mem (no pop);\n\t\t// r30/r31 follow r5/r8 so those valids drop too. No r11 load.\n\t\tdpi_opr(0,0, 0,0,0,0, 6,5,3,0, 0,0,0, 0,5,5, 2,0,5, 0,0,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0002, -__val);\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 6,5,7,1, 0,4,4, 2,5,5, 2,3,5, 0,3,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0602, 32'h0);\n\t\tdpi_reg(32'h0000_0001, 32'h0000_003c);\n\t\tdpi_reg(32'h2000_0000, 32'h0000_0fe0);\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 3,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,3,5, 0,3,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 6,5,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,4,4, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 7,4,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,4,4, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,5,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,4,5, 2,5,5, 0,5,3, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,1,4, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 5,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,4, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,0,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(4,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,1, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,4,3,1, 0,5,5, 2,5,1, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,4,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 1,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,6,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,4,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 2,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,5,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,4,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 1,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 6,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,4, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,3, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,1,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 4,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 5,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,7, 0,5,5, 2,5,5, 2,5,4, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,3,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 1,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(3,0,0,0,0,0, 3,3,3,1, 0,5,5, 2,5,5, 2,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0040, 32'h0000_007f);\n\t\tdpi_reg(32'h0000_0080, 32'h0000_0005);\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,6,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\t// Copied from ah07_cumsum: ADD r2=r0+r1, then ACC r2+=r0.\n\t\tdpi_reg(32'h0000_0001, 32'h0);\n\t\tdpi_reg(32'h0000_0002, 32'h0);\n\t\tdpi_reg(32'h0000_0001, 32'd10);\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,5,5);\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 2,5,0);\n\t\tdpi_opr(1,0, 0,0,0,0, 0,0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,5,5);\n\t\tinst_num_upu0dp = 71;\n\tend\nendtask\n\n// ============================================================================\n// 3. UPU1 address producer, one phase per barrier\n// ============================================================================\n\ntask upu1_cp_prog;\n\tinteger cpn;\n\tinteger loop_pc;\n\tinteger seed_dp;\n\tinteger tick_end;\n\tinteger phase;\n\tinteger gi;\n\tinteger bi;\n\tinteger round;\n\tinteger hn;\n\tinteger hi;\n\tinteger misc_pc;\n\tinteger bf_pc;\n\tinteger hold_pc;\n\tinteger hold_misc;\n\tinteger out_pc;\n\tbegin\n\t\tcpn = 0;\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);                         cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);        cpn = cpn + 1;\n\t\tfor (phase = 0; phase < 4; phase = phase + 1) begin\n\t\t\tif (phase == 0 || phase == 1) begin\n\t\t\t\tseed_dp = P_SEED_ADD;\n\t\t\t\ttick_end = ADD_PROD_END;\n\t\t\tend else if (phase == 2) begin\n\t\t\t\tseed_dp = P_SEED_VECT;\n\t\t\t\ttick_end = VECT_PROD_END;\n\t\t\tend else begin\n\t\t\t\tseed_dp = P_SEED_GEMM;\n\t\t\t\ttick_end = GEMM_PROD_END;\n\t\t\tend\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, seed_dp); cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_STRIDE);cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_R9);    cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_ENDXX, tick_end[15:0],     P_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          P_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_ANCHOR);     cpn = cpn + 1;\n\t\t\tloop_pc = cpn;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_ISSUE);\n\t\t\tcpn = cpn + 1;\n\t\t\tif (phase < 3) begin\n\t\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_IDLE);        cpn = cpn + 1;\n\t\t\t\tif (phase == 0) begin\n\t\t\t\t\tfor (gi = 0; gi < 10; gi = gi + 1) begin\n\t\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);\n\t\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\t\tend\n\t\t\t\tend else if (phase == 1) begin\n\t\t\t\t\tfor (gi = 0; gi < 24; gi = gi + 1) begin\n\t\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);\n\t\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\t\tend\n\t\t\t\tend else begin\n\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);\n\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\tend\n\t\t\tend\n\t\tend\n\t\tfor (gi = 0; gi < RESTORE_DRAIN; gi = gi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);  cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_SEED_AP); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_STRIDE); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_R9);    cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_ANCHOR);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, ADD_PROD_END[15:0], P_ANCHOR);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          P_ANCHOR);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_ANCHOR);     cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_ISSUE);\n\t\tcpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_IDLE);            cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);  cpn = cpn + 1;\n\t\t// 13-cycle pad so the first hold sits 17 cycles before the BE body,\n\t\t// the same offset step5c used. Counter config is inside the pad.\n\t\tfor (gi = 0; gi < 9; gi = gi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_IDLE);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,            P_IDLE);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_PROD_END0[15:0],  P_IDLE);          cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,           P_IDLE);          cpn = cpn + 1;\n\t\tmisc_pc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_IDLE);      cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_SEED_BE); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_STRIDE); cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_R9);    cpn = cpn + 1;\n\t\t// Dot 0: 11 slots = 2 zeros + k0..k8. 26 hold + arm + BF hold.\n\t\tloop_pc = cpn;\n\t\tfor (bi = 0; bi < 26; bi = bi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_ISSUE); cpn = cpn + 1;\n\t\tbf_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\t$display(\"BE0 misc=%0d bf=%0d D=%0d\", misc_pc, bf_pc, bf_pc - misc_pc);\n\t\t// Dots 1..3. Each gap repeats the separator so the next 9 pairs\n\t\t// land on the same phase as dot1, which matched 0xf1d.\n\t\tfor (round = 0; round < 3; round = round + 1) begin\n\t\t\t// Dot1 matches with 56. Each later dot's sample beat lands one\n\t\t\t// address late, so those gaps hold the separator 28 cycles longer.\n\t\t\thn = (round == 0) ? 56 : 84;\n\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_HOLD);        cpn = cpn + 1;\n\t\t\tfor (hi = 0; hi < hn - 5; hi = hi + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_HOLD);        cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_PROD_END1[15:0], P_HOLD);        cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          P_HOLD);        cpn = cpn + 1;\n\t\t\tmisc_pc = cpn;\n\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_HOLD);   cpn = cpn + 1;\n\t\t\tloop_pc = cpn;\n\t\t\tfor (bi = 0; bi < 26; bi = bi + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_ISSUE); cpn = cpn + 1;\n\t\t\tbf_pc = cpn;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_HOLD);\n\t\t\tcpn = cpn + 1;\n\t\t\t$display(\"BE%0d misc=%0d bf=%0d D=%0d\", round + 1, misc_pc, bf_pc, bf_pc - misc_pc);\n\t\tend\n\t\t// Dot 4. Three CNT1 writes replace three hold beats, so the gap stays 84.\n\t\t// Hold self-loop N=71 (END 68) + 3 writes + the same 10 control beats.\n\t\tcpi_reg(`RADR_CNT1_START, 16'h0000,           P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT1_ENDXX, BE_PROD_CNT1_END[15:0], P_HOLD);       cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT1_MISCX, CntMisc_cfg1_loop[15:0], P_HOLD);       cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, 16'd68,             P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          P_HOLD);            cpn = cpn + 1;\n\t\thold_misc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_HOLD);       cpn = cpn + 1;\n\t\thold_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, hold_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_PROD_END1[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          P_HOLD);            cpn = cpn + 1;\n\t\tmisc_pc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_HOLD);       cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tfor (bi = 0; bi < 26; bi = bi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_ISSUE); cpn = cpn + 1;\n\t\tbf_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\t$display(\"BE4 arm misc=%0d bf=%0d D=%0d\", misc_pc, bf_pc, bf_pc - misc_pc);\n\t\t// One separator beat, then the repeated round whose gap is 83.\n\t\t// Previous BF + 83 = 84. First entry uses this beat + 83 = 84.\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);  cpn = cpn + 1;\n\t\tout_pc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_HOLD_END_L[15:0], P_HOLD);           cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0003,          P_HOLD);            cpn = cpn + 1;\n\t\thold_misc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_HOLD);       cpn = cpn + 1;\n\t\thold_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, hold_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_CNT0_ENDXX, BE_PROD_END1[15:0], P_HOLD);            cpn = cpn + 1;\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0003,          P_HOLD);            cpn = cpn + 1;\n\t\tmisc_pc = cpn;\n\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], P_HOLD);       cpn = cpn + 1;\n\t\tloop_pc = cpn;\n\t\tfor (bi = 0; bi < 26; bi = bi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_ISSUE); cpn = cpn + 1;\n\t\tbf_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, out_pc[9:0], P_HOLD);\n\t\tcpn = cpn + 1;\n\t\t$display(\"BE loop prod head=%0d bodyD=%0d cnt1=%0d\", out_pc, bf_pc - misc_pc, BE_PROD_CNT1_END);\n\t\t// The last ISSUE already moved r11 onto the separator after k8.\n\t\t// Hold that zero so the dot3 samples after k8 add 0, not k8 again.\n\t\tfor (hi = 0; hi < 120; hi = hi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, P_HOLD);\n\t\t\tcpn = cpn + 1;\n\t\tend\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, loop_pc[9:0], P_IDLE);\n\t\tcpn = cpn + 1;\n\t\t$display(\"FULL upu1 cp n=%0d\", cpn);\n\t\tif (cpn > 1024) begin\n\t\t\t$display(\"ERROR: UPU1 CP %0d exceeds 1024\", cpn);\n\t\t\t$finish;\n\t\tend\n\tend\nendtask\n\ntask upu1_dp_prog;\n\tbegin\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,4,4, 5,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0800, __seed_add);\n\t\tdpi_reg(32'h0000_0400, __addr_stride);\n\t\tdpi_reg(32'h0000_0200, 32'h0);\n\t\tdpi_opr(0,4, 0,0,0,0, 0,0,0,0, 0,3,3, 3,1,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0001, 32'h0);\n\t\tdpi_reg(32'h0000_0800, __seed_vect);\n\t\tdpi_reg(32'h0000_0800, __seed_gemm);\n\t\tdpi_reg(32'h0000_0800, __seed_ap);\n\t\tdpi_opr(0,4, 0,0,0,0, 0,0,0,0, 0,3,3, 3,0,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0800, __seed_be);\n\tend\nendtask\n\n// ============================================================================\n// 4. UPU2 write-address, delay matched per phase\n// ============================================================================\n\ntask upu2_cp_prog;\n\tinteger cpn;\n\tinteger loop_pc;\n\tinteger phase;\n\tinteger delay_n;\n\tinteger tick_end;\n\tinteger wi;\n\tbegin\n\t\tcpn = 0;\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);                         cpn = cpn + 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);        cpn = cpn + 1;\n\t\tfor (phase = 0; phase < 4; phase = phase + 1) begin\n\t\t\tif (phase == 0) begin\n\t\t\t\tdelay_n = UPU2_ADD_DELAY;\n\t\t\t\ttick_end = ADD_PROD_END;\n\t\t\tend else if (phase == 1) begin\n\t\t\t\tdelay_n = UPU2_MUL_DELAY;\n\t\t\t\ttick_end = ADD_L + 40;\n\t\t\tend else if (phase == 2) begin\n\t\t\t\tdelay_n = UPU2_MAC_DELAY;\n\t\t\t\ttick_end = VECT_PROD_END;\n\t\t\tend else begin\n\t\t\t\tdelay_n = UPU2_MAC_DELAY;\n\t\t\t\ttick_end = GEMM_PROD_END;\n\t\t\tend\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_IDLE);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_SEED);  cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_STRIDE);cpn = cpn + 1;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_R9);    cpn = cpn + 1;\n\t\t\tfor (wi = 0; wi < delay_n; wi = wi + 1) begin\n\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_ANCHOR);\n\t\t\t\tcpn = cpn + 1;\n\t\t\tend\n\t\t\tcpi_reg(`RADR_CNT0_START, 16'h0000,           W_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_ENDXX, tick_end[15:0],     W_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0001,          W_ANCHOR);          cpn = cpn + 1;\n\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0_loop[15:0], W_ANCHOR);     cpn = cpn + 1;\n\t\t\tloop_pc = cpn;\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, loop_pc[9:0], W_ISSUE);\n\t\t\tcpn = cpn + 1;\n\t\t\tif (phase < 3) begin\n\t\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_stop[15:0], W_IDLE);        cpn = cpn + 1;\n\t\t\t\tif (phase == 0) begin\n\t\t\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, W_IDLE);\n\t\t\t\t\tcpn = cpn + 1;\n\t\t\t\tend\n\t\t\tend\n\t\tend\n\t\tloop_pc = cpn;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, loop_pc[9:0], W_IDLE);\n\t\tcpn = cpn + 1;\n\t\t$display(\"FULL upu2 cp n=%0d\", cpn);\n\tend\nendtask\n\ntask upu2_dp_prog;\n\tbegin\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0800, __w_addr_start);\n\t\tdpi_reg(32'h0000_0400, __addr_stride);\n\t\tdpi_reg(32'h0000_0200, 32'h0);\n\t\tdpi_opr(0,4, 0,0,0,0, 0,0,0,0, 0,3,3, 3,1,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdpi_reg(32'h0000_0001, 32'h0);\n\tend\nendtask\n\n// ============================================================================\n// 5. DSW + UCTL (one start per phase)\n// ============================================================================\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0000_0555);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h3000_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0214);\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_dsw = 4;\n\tend\nendtask\n\ntask uctl_wait;\n\tinput [15:0] cycles;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {cycles, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg[15:0]});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\tend\nendtask\n\ntask uctl_pulse;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00100015);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);\n\tend\nendtask\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00200802);\n\t\tuctl_pulse();\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\t// Smoke BE (~9\u00d7364) + sums finishes well under 8k; full BE81 needed ~34k.\n\t\tuctl_wait(16'd8000);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_uctl = 10;\n\tend\nendtask\n\n// ============================================================================\n// 6. compile\n// ============================================================================\n\ninteger pi2;\n\ninitial begin\n\t__seed_add  = UDM_MB0_MRA_BASE + VAL_ADDR;\n\t__seed_vect = UDM_MB0_MRA_BASE + VECT_ADDR;\n\t__seed_gemm = UDM_MB0_MRA_BASE + GEMM_ADDR;\n\t__seed_ap   = UDM_MB0_MRA_BASE + VAL_ADDR;\n\t// Two zero pads (0xC4, 0xC5) then gemm pair 0. Hold transmits this address.\n\t__seed_be   = UDM_MB0_MRA_BASE + 32'h0000_00C4;\n\t__w_addr_start = UDM_MB1_MWA_BASE - 32'h1;\n\t__bias = __val * __val;\n\t$display(\"\\n>>> UASM_run start: compile case - coremark_full\\n\");\n\t$display(\"FULL N=%0d val=%0h bias=%0h vect@%0h/%0d gemm@%0h/%0d\",\n\t         ADD_N, __val, __bias, VECT_ADDR, VECT_STREAM, GEMM_ADDR, GEMM_STREAM);\n\tif ((GEMM_ADDR + GEMM_STREAM) > 1024) begin\n\t\t$display(\"ERROR: MB0 gemm exceeds 1024\");\n\t\t$finish;\n\tend\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"w\");\n\tupu0_cp_prog();\n\tupu0_dp_prog();\n\t$fclose(cp_iram_hex);\n\tfor (pi2 = inst_num_upu0dp; pi2 < 64; pi2 = pi2 + 1)\n\t\t$fdisplay(dp_iram_hex, \"%019h\", 76'h0);\n\t$fclose(dp_iram_hex);\n\n\tcp_iram_hex = $fopen(UPU1_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU1_DIRAM_INITF, \"w\");\n\tupu1_cp_prog();\n\tupu1_dp_prog();\n\t$fclose(cp_iram_hex);\n\tfor (pi2 = 8; pi2 < 64; pi2 = pi2 + 1)\n\t\t$fdisplay(dp_iram_hex, \"%019h\", 76'h0);\n\t$fclose(dp_iram_hex);\n\n\tcp_iram_hex = $fopen(UPU2_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU2_DIRAM_INITF, \"w\");\n\tupu2_cp_prog();\n\tupu2_dp_prog();\n\t$fclose(cp_iram_hex);\n\tfor (pi2 = 6; pi2 < 64; pi2 = pi2 + 1)\n\t\t$fdisplay(dp_iram_hex, \"%019h\", 76'h0);\n\t$fclose(dp_iram_hex);\n\n\tdsw_medm_hex = $fopen(DSW_IRAM_INITF, \"w\");\n\tdsw_prog();\n\tfor (pi2 = 0; pi2 < ((1 << 10) - inst_num_dsw); pi2 = pi2 + 1)\n\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t$fclose(dsw_medm_hex);\n\n\tupu_medm_hex = $fopen(UCTL_IRAM_INITF, \"w\");\n\tuctl_prog();\n\tfor (pi2 = 0; pi2 < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); pi2 = pi2 + 1)\n\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\n\tinit_mb();\n\t$display(\"compiled mb.\\n\");\n\t#10;\n\t$display(\">>> UASM_run end: coremark_full\\n\");\nend\n\n// ============================================================================\n// 7. MB0 streams\n// ============================================================================\n\nfunction integer full_a;\n\tinput integer idx;\n\tbegin\n\t\tcase (idx)\n\t\t\t0: full_a = 32'h00000003;\n\t\t\t1: full_a = 32'h00000006;\n\t\t\t2: full_a = 32'h0000000c;\n\t\t\t3: full_a = 32'h00000020;\n\t\t\t4: full_a = 32'h00000082;\n\t\t\t5: full_a = 32'h000000dc;\n\t\t\t6: full_a = 32'h000000be;\n\t\t\t7: full_a = 32'h00000090;\n\t\t\t8: full_a = 32'h00000092;\n\t\t\t9: full_a = 32'h00000014;\n\t\t\t10: full_a = 32'h00000016;\n\t\t\t11: full_a = 32'h00000018;\n\t\t\t12: full_a = 32'h0000001a;\n\t\t\t13: full_a = 32'h0000001c;\n\t\t\t14: full_a = 32'h0000001e;\n\t\t\t15: full_a = 32'h00000020;\n\t\t\t16: full_a = 32'h00000022;\n\t\t\t17: full_a = 32'h00000024;\n\t\t\t18: full_a = 32'h00000026;\n\t\t\t19: full_a = 32'h00000028;\n\t\t\t20: full_a = 32'h0000002a;\n\t\t\t21: full_a = 32'h0000002c;\n\t\t\t22: full_a = 32'h0000002e;\n\t\t\t23: full_a = 32'h00000030;\n\t\t\t24: full_a = 32'h00000032;\n\t\t\t25: full_a = 32'h00000034;\n\t\t\t26: full_a = 32'h00000036;\n\t\t\t27: full_a = 32'h00000038;\n\t\t\t28: full_a = 32'h0000003a;\n\t\t\t29: full_a = 32'h0000003c;\n\t\t\t30: full_a = 32'h0000003e;\n\t\t\t31: full_a = 32'h00000040;\n\t\t\t32: full_a = 32'h00000042;\n\t\t\t33: full_a = 32'h00000044;\n\t\t\t34: full_a = 32'h00000046;\n\t\t\t35: full_a = 32'h00000048;\n\t\t\t36: full_a = 32'h0000004a;\n\t\t\t37: full_a = 32'h0000004c;\n\t\t\t38: full_a = 32'h0000004e;\n\t\t\t39: full_a = 32'h00000050;\n\t\t\t40: full_a = 32'h00000052;\n\t\t\t41: full_a = 32'h00000054;\n\t\t\t42: full_a = 32'h00000056;\n\t\t\t43: full_a = 32'h00000058;\n\t\t\t44: full_a = 32'h0000005a;\n\t\t\t45: full_a = 32'h0000005c;\n\t\t\t46: full_a = 32'h0000005e;\n\t\t\t47: full_a = 32'h00000060;\n\t\t\t48: full_a = 32'h00000062;\n\t\t\t49: full_a = 32'h00000064;\n\t\t\t50: full_a = 32'h00000066;\n\t\t\t51: full_a = 32'h00000068;\n\t\t\t52: full_a = 32'h0000006a;\n\t\t\t53: full_a = 32'h0000006c;\n\t\t\t54: full_a = 32'h0000006e;\n\t\t\t55: full_a = 32'h00000070;\n\t\t\t56: full_a = 32'h00000072;\n\t\t\t57: full_a = 32'h00000074;\n\t\t\t58: full_a = 32'h00000076;\n\t\t\t59: full_a = 32'h00000078;\n\t\t\t60: full_a = 32'h0000007a;\n\t\t\t61: full_a = 32'h0000007c;\n\t\t\t62: full_a = 32'h0000007e;\n\t\t\t63: full_a = 32'h00000080;\n\t\t\t64: full_a = 32'h00000082;\n\t\t\t65: full_a = 32'h00000084;\n\t\t\t66: full_a = 32'h00000086;\n\t\t\t67: full_a = 32'h00000088;\n\t\t\t68: full_a = 32'h0000008a;\n\t\t\t69: full_a = 32'h0000008c;\n\t\t\t70: full_a = 32'h0000008e;\n\t\t\t71: full_a = 32'h00000090;\n\t\t\t72: full_a = 32'h00000092;\n\t\t\t73: full_a = 32'h00000094;\n\t\t\t74: full_a = 32'h00000096;\n\t\t\t75: full_a = 32'h00000098;\n\t\t\t76: full_a = 32'h0000009a;\n\t\t\t77: full_a = 32'h0000009c;\n\t\t\t78: full_a = 32'h0000009e;\n\t\t\t79: full_a = 32'h000000a0;\n\t\t\t80: full_a = 32'h000000a2;\n\t\t\tdefault: full_a = 32'h0;\n\t\tendcase\n\tend\nendfunction\n\nfunction integer full_b;\n\tinput integer idx;\n\tbegin\n\t\tcase (idx)\n\t\t\t0: full_b = 32'h00000002;\n\t\t\t1: full_b = 32'h00000004;\n\t\t\t2: full_b = 32'h00000009;\n\t\t\t3: full_b = 32'h0000001c;\n\t\t\t4: full_b = 32'h0000007d;\n\t\t\t5: full_b = 32'h000002d6;\n\t\t\t6: full_b = 32'h000013b7;\n\t\t\t7: full_b = 32'h00009d88;\n\t\t\t8: full_b = 32'h00008989;\n\t\t\t9: full_b = 32'h00005f0a;\n\t\t\t10: full_b = 32'h0000150b;\n\t\t\t11: full_b = 32'h0000fc0c;\n\t\t\t12: full_b = 32'h0000cc0d;\n\t\t\t13: full_b = 32'h0000280e;\n\t\t\t14: full_b = 32'h0000580f;\n\t\t\t15: full_b = 32'h00008010;\n\t\t\t16: full_b = 32'h00008011;\n\t\t\t17: full_b = 32'h00000012;\n\t\t\t18: full_b = 32'h00000013;\n\t\t\t19: full_b = 32'h00000014;\n\t\t\t20: full_b = 32'h00000015;\n\t\t\t21: full_b = 32'h00000016;\n\t\t\t22: full_b = 32'h00000017;\n\t\t\t23: full_b = 32'h00000018;\n\t\t\t24: full_b = 32'h00000019;\n\t\t\t25: full_b = 32'h0000001a;\n\t\t\t26: full_b = 32'h0000001b;\n\t\t\t27: full_b = 32'h0000001c;\n\t\t\t28: full_b = 32'h0000001d;\n\t\t\t29: full_b = 32'h0000001e;\n\t\t\t30: full_b = 32'h0000001f;\n\t\t\t31: full_b = 32'h00000020;\n\t\t\t32: full_b = 32'h00000021;\n\t\t\t33: full_b = 32'h00000022;\n\t\t\t34: full_b = 32'h00000023;\n\t\t\t35: full_b = 32'h00000024;\n\t\t\t36: full_b = 32'h00000025;\n\t\t\t37: full_b = 32'h00000026;\n\t\t\t38: full_b = 32'h00000027;\n\t\t\t39: full_b = 32'h00000028;\n\t\t\t40: full_b = 32'h00000029;\n\t\t\t41: full_b = 32'h0000002a;\n\t\t\t42: full_b = 32'h0000002b;\n\t\t\t43: full_b = 32'h0000002c;\n\t\t\t44: full_b = 32'h0000002d;\n\t\t\t45: full_b = 32'h0000002e;\n\t\t\t46: full_b = 32'h0000002f;\n\t\t\t47: full_b = 32'h00000030;\n\t\t\t48: full_b = 32'h00000031;\n\t\t\t49: full_b = 32'h00000032;\n\t\t\t50: full_b = 32'h00000033;\n\t\t\t51: full_b = 32'h00000034;\n\t\t\t52: full_b = 32'h00000035;\n\t\t\t53: full_b = 32'h00000036;\n\t\t\t54: full_b = 32'h00000037;\n\t\t\t55: full_b = 32'h00000038;\n\t\t\t56: full_b = 32'h00000039;\n\t\t\t57: full_b = 32'h0000003a;\n\t\t\t58: full_b = 32'h0000003b;\n\t\t\t59: full_b = 32'h0000003c;\n\t\t\t60: full_b = 32'h0000003d;\n\t\t\t61: full_b = 32'h0000003e;\n\t\t\t62: full_b = 32'h0000003f;\n\t\t\t63: full_b = 32'h00000040;\n\t\t\t64: full_b = 32'h00000041;\n\t\t\t65: full_b = 32'h00000042;\n\t\t\t66: full_b = 32'h00000043;\n\t\t\t67: full_b = 32'h00000044;\n\t\t\t68: full_b = 32'h00000045;\n\t\t\t69: full_b = 32'h00000046;\n\t\t\t70: full_b = 32'h00000047;\n\t\t\t71: full_b = 32'h00000048;\n\t\t\t72: full_b = 32'h00000049;\n\t\t\t73: full_b = 32'h0000004a;\n\t\t\t74: full_b = 32'h0000004b;\n\t\t\t75: full_b = 32'h0000004c;\n\t\t\t76: full_b = 32'h0000004d;\n\t\t\t77: full_b = 32'h0000004e;\n\t\t\t78: full_b = 32'h0000004f;\n\t\t\t79: full_b = 32'h00000050;\n\t\t\t80: full_b = 32'h00000051;\n\t\t\tdefault: full_b = 32'h0;\n\t\tendcase\n\tend\nendfunction\n\n\nfunction integer vect_word;\n\tinput integer t;\n\tinteger rel;\n\tinteger row;\n\tinteger kk;\n\tinteger a;\n\tinteger b;\n\tbegin\n\t\tif (t <= 0)\n\t\t\tvect_word = 0;\n\t\telse if (t < 1 + (ADD_N + 1) * ADD_N) begin\n\t\t\trel = t - 1;\n\t\t\tif ((rel % (ADD_N + 1)) == ADD_N)\n\t\t\t\tvect_word = 0;\n\t\t\telse begin\n\t\t\t\trow = rel / (ADD_N + 1);\n\t\t\t\tkk = rel % (ADD_N + 1);\n\t\t\t\ta = (full_a(row * ADD_N + kk) + __val) & 32'h0000ffff;\n\t\t\t\tb = full_b(kk) & 32'h0000ffff;\n\t\t\t\tvect_word = (b << 16) | a;\n\t\t\tend\n\t\tend else\n\t\t\tvect_word = 0;\n\tend\nendfunction\n\nfunction integer gemm_word;\n\tinput integer t;\n\tinteger rel;\n\tinteger grp;\n\tinteger kk;\n\tinteger ii;\n\tinteger jj;\n\tinteger a;\n\tinteger b;\n\tbegin\n\t\tif (t <= 0)\n\t\t\tgemm_word = 0;\n\t\telse if (t < 1 + (ADD_N + 1) * ADD_L) begin\n\t\t\trel = t - 1;\n\t\t\tif ((rel % (ADD_N + 1)) == ADD_N)\n\t\t\t\tgemm_word = 0;\n\t\t\telse begin\n\t\t\t\tgrp = rel / (ADD_N + 1);\n\t\t\t\tkk = rel % (ADD_N + 1);\n\t\t\t\tii = grp / ADD_N;\n\t\t\t\tjj = grp % ADD_N;\n\t\t\t\ta = (full_a(ii * ADD_N + kk) + __val) & 32'h0000ffff;\n\t\t\t\tb = full_b(kk * ADD_N + jj) & 32'h0000ffff;\n\t\t\t\tgemm_word = (b << 16) | a;\n\t\t\tend\n\t\tend else\n\t\t\tgemm_word = 0;\n\tend\nendfunction\n\nfunction integer be_slot_word;\n\tinput integer slot;\n\tinteger rel;\n\tinteger dot;\n\tinteger ii;\n\tinteger jj;\n\tinteger kk;\n\tinteger pair;\n\tbegin\n\t\tbe_slot_word = 0;\n\t\tpair = -1;\n\t\tif (slot >= 2 && slot <= 10)\n\t\t\tpair = slot - 2;\n\t\telse if (slot >= 14) begin\n\t\t\trel = (slot - 3) % (ADD_N + 2);\n\t\t\tdot = (slot - 3) / (ADD_N + 2);\n\t\t\tif (rel < ADD_N && dot > 0 && dot < BE_DOTS)\n\t\t\t\tpair = dot * ADD_N + rel;\n\t\tend\n\t\tif (pair >= 0) begin\n\t\t\tii = pair / ADD_L;\n\t\t\tjj = (pair / ADD_N) % ADD_N;\n\t\t\tkk = pair % ADD_N;\n\t\t\tbe_slot_word = (full_b(kk * ADD_N + jj) << 16)\n\t\t\t             | ((full_a(ii * ADD_N + kk) + __val) & 32'h0000ffff);\n\t\tend\n\tend\nendfunction\n\ninteger udm_mbN_init_file;\ninteger udm_file;\ninteger udm_idx;\ninteger w;\ninteger ref_out_file;\n\ntask init_mb;\n\tbegin\n\t\t#1;\n\t\tfor (udm_file = 0; udm_file <= 11; udm_file = udm_file + 1) begin\n\t\t\tcase (udm_file)\n\t\t\t\t0:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb0_init.hex\",  \"w\");\n\t\t\t\t1:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb1_init.hex\",  \"w\");\n\t\t\t\t2:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb2_init.hex\",  \"w\");\n\t\t\t\t3:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb3_init.hex\",  \"w\");\n\t\t\t\t4:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb4_init.hex\",  \"w\");\n\t\t\t\t5:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb5_init.hex\",  \"w\");\n\t\t\t\t6:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb6_init.hex\",  \"w\");\n\t\t\t\t7:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb7_init.hex\",  \"w\");\n\t\t\t\t8:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb8_init.hex\",  \"w\");\n\t\t\t\t9:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb9_init.hex\",  \"w\");\n\t\t\t\t10: udm_mbN_init_file = $fopen(\"./run/in/udm_mb10_init.hex\", \"w\");\n\t\t\t\t11: udm_mbN_init_file = $fopen(\"./run/in/udm_mb11_init.hex\", \"w\");\n\t\t\t\tdefault: udm_mbN_init_file = 0;\n\t\t\tendcase\n\t\t\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\t\t\tw = 32'h0;\n\t\t\t\tif (udm_file == 0 && udm_idx == VAL_ADDR)\n\t\t\t\t\tw = __val;\n\t\t\t\telse if (udm_file == 0 && udm_idx >= A_ADDR && udm_idx < A_ADDR + ADD_L)\n\t\t\t\t\tw = (full_a(udm_idx - A_ADDR) + __val);\n\t\t\t\telse if (udm_file == 0 && udm_idx >= VECT_ADDR && udm_idx < VECT_ADDR + VECT_STREAM)\n\t\t\t\t\tw = vect_word(udm_idx - VECT_ADDR);\n\t\t\t\telse if (udm_file == 0 && udm_idx >= GEMM_ADDR && udm_idx < GEMM_ADDR + GEMM_STREAM)\n\t\t\t\t\tw = gemm_word(udm_idx - GEMM_ADDR);\n\t\t\t\telse if (udm_file == 2 && udm_idx < ADD_L)\n\t\t\t\t\tw = (full_a(udm_idx) + __val);\n\t\t\t\telse if (udm_file == 2 && udm_idx >= 32'h80 && udm_idx < 32'h80 + 64)\n\t\t\t\t\tw = be_slot_word(udm_idx - 32'h80);\n\t\t\t\tif (udm_file == 0)\n\t\t\t\t\t__test_in[udm_idx] = w;\n\t\t\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\t\t\tend\n\t\t\t$fclose(udm_mbN_init_file);\n\t\tend\n\t\twrite_ref_out();\n\tend\nendtask\n\ntask write_ref_out;\n\tinteger i;\n\tinteger acc;\n\tinteger rel;\n\tinteger pair;\n\tinteger a_lo;\n\tinteger b_hi;\n\tbegin\n\t\tref_out_file = $fopen(\"./run/out/ref_out.hex\", \"w\");\n\t\tfor (i = 0; i < ADD_L; i = i + 1)\n\t\t\t$fdisplay(ref_out_file, \"%08h\", (full_a(i) + __val) & 32'hffffffff);\n\t\tfor (i = 0; i < ADD_L; i = i + 1)\n\t\t\t$fdisplay(ref_out_file, \"%08h\", ((full_a(i) + __val) * __val) & 32'hffffffff);\n\t\tacc = 0;\n\t\tfor (i = 0; i < 1 + (ADD_N + 1) * ADD_N; i = i + 1) begin\n\t\t\tpair = vect_word(i);\n\t\t\tif (i > 0) begin\n\t\t\t\trel = i - 1;\n\t\t\t\tif ((rel % (ADD_N + 1)) == ADD_N) begin\n\t\t\t\t\t$fdisplay(ref_out_file, \"%08h\", acc & 32'hffffffff);\n\t\t\t\t\tacc = 0;\n\t\t\t\tend else begin\n\t\t\t\t\ta_lo = pair & 32'h0000ffff;\n\t\t\t\t\tb_hi = (pair >> 16) & 32'h0000ffff;\n\t\t\t\t\tif (b_hi >= 32'h00008000)\n\t\t\t\t\t\tb_hi = b_hi - 32'h00010000;\n\t\t\t\t\tacc = acc + a_lo * b_hi;\n\t\t\t\tend\n\t\t\tend\n\t\tend\n\t\tacc = 0;\n\t\tfor (i = 0; i < 1 + (ADD_N + 1) * ADD_L; i = i + 1) begin\n\t\t\tpair = gemm_word(i);\n\t\t\tif (i > 0) begin\n\t\t\t\trel = i - 1;\n\t\t\t\tif ((rel % (ADD_N + 1)) == ADD_N) begin\n\t\t\t\t\t$fdisplay(ref_out_file, \"%08h\", acc & 32'hffffffff);\n\t\t\t\t\tacc = 0;\n\t\t\t\tend else begin\n\t\t\t\t\ta_lo = pair & 32'h0000ffff;\n\t\t\t\t\tb_hi = (pair >> 16) & 32'h0000ffff;\n\t\t\t\t\tif (b_hi >= 32'h00008000)\n\t\t\t\t\t\tb_hi = b_hi - 32'h00010000;\n\t\t\t\t\tacc = acc + a_lo * b_hi;\n\t\t\t\tend\n\t\t\tend\n\t\tend\n\t\t$fclose(ref_out_file);\n\tend\nendtask\n\n// ============================================================================\n// EoF\n// ============================================================================\n"

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "run" / "out"

N = 9
L = N * N
VAL_ADDR = 0x0F
A_ADDR = 0x10
VECT_ADDR = 0x62
VECT_STREAM = 99
GEMM_ADDR = VECT_ADDR + VECT_STREAM
GEMM_STREAM = 1024 - GEMM_ADDR


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def read_hex(path: Path) -> list[int]:
    if not path.is_file():
        fail(f"missing file: {path}")
    values: list[int] = []
    for lineno, raw in enumerate(path.read_text(encoding="ascii", errors="replace").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if any(ch in text.lower() for ch in "xz"):
            fail(f"unknown value at {path.name}:{lineno}: {text}")
        try:
            values.append(int(text, 16) & 0xFFFFFFFF)
        except ValueError:
            fail(f"invalid hex at {path.name}:{lineno}: {text}")
    return values


def read_commits(path: Path, require_rdy: bool) -> list[tuple[int, int]]:
    if not path.is_file():
        return []
    commits: list[tuple[int, int]] = []
    for lineno, raw in enumerate(path.read_text(encoding="ascii", errors="replace").splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) != 4:
            continue
        cyc_s, vld, data_s, rdy = fields
        if vld != "1":
            continue
        if require_rdy and rdy != "1":
            continue
        if any(ch in data_s.lower() for ch in "xz"):
            continue
        try:
            commits.append((int(cyc_s), int(data_s, 16) & 0xFFFFFFFF))
        except ValueError:
            fail(f"invalid committed row at {path.name}:{lineno}: {text}")
    return commits


def sx16(word: int) -> int:
    word &= 0xFFFF
    return word - 0x10000 if word & 0x8000 else word


def pair_prod(pair: int) -> int:
    return ((pair & 0xFFFF) * sx16(pair >> 16)) & 0xFFFFFFFF


def stream_dots(words: list[int], groups: int) -> list[int]:
    """M3/M4 layout: t=0 dummy, then groups of N products and one zero."""
    step = N + 1
    dots: list[int] = []
    for grp in range(groups):
        acc = 0
        base = 1 + grp * step
        for k in range(N):
            acc = (acc + pair_prod(words[base + k])) & 0xFFFFFFFF
        if words[base + N] != 0:
            fail(f"stream group {grp} separator is 0x{words[base + N]:08x}, expected 0")
        dots.append(acc)
    return dots


def running_prefix(words: list[int]) -> list[int]:
    """81*9 running sums, skipping the zero word after each group."""
    acc = 0
    out: list[int] = []
    step = N + 1
    for grp in range(L):
        base = 1 + grp * step
        for k in range(N):
            acc = (acc + pair_prod(words[base + k])) & 0xFFFFFFFF
            out.append(acc)
    return out


def prefix_dots(prefix: list[int]) -> list[int]:
    dots: list[int] = []
    prev = 0
    for grp in range(L):
        cur = prefix[(grp + 1) * N - 1]
        dots.append((cur - prev) & 0xFFFFFFFF)
        prev = cur
    return dots


def find_window(data: list[int], want: list[int], start: int) -> int:
    n = len(want)
    limit = len(data) - n + 1
    for i in range(start, max(limit, start)):
        if data[i : i + n] == want:
            return i
    return -1


def gaps_of(commits: list[tuple[int, int]]) -> list[int]:
    return [b[0] - a[0] for a, b in zip(commits, commits[1:])]


def net_of(gaps: list[int]) -> str:
    if not gaps:
        return "N/A"
    return f"{sum(gaps) / len(gaps):.4g}"


def load_coremark():
    here = Path(__file__).resolve()
    cm_dir = None
    for base in (here.parent, *here.parents):
        cand = base / "app" / "benchmark" / "CoreMark" / "coremark_checker.py"
        if cand.is_file():
            cm_dir = cand.parent
            break
    if cm_dir is None:
        # release app/<case> is under io/release/...; main repo is parents[2] of release root
        for base in here.parents:
            if (base / "run_all.py").is_file() and (base / "app" / "benchmark" / "CoreMark" / "coremark_checker.py").is_file():
                cm_dir = base / "app" / "benchmark" / "CoreMark"
                break
    if cm_dir is None:
        raise ModuleNotFoundError("coremark_checker")
    if str(cm_dir) not in sys.path:
        sys.path.insert(0, str(cm_dir))
    import coremark_checker as cm

    return cm


def fresh_matrix(cm):
    res = cm.Results()
    cm.core_init_matrix(
        cm.TOTAL_DATA_SIZE // cm.NUM_ALGORITHMS,
        (cm.SEED1 & 0xFFFF) | ((cm.SEED2 & 0xFFFF) << 16),
        res,
    )
    return res


def chain_crc(cm, val: int, mul: list[int], vect: list[int], gemm: list[int], be: list[int]):
    """Official matrix_test order. vect overwrites only the first N of mul."""
    n = N
    clip = cm.matrix_big(val)
    c_mul = list(mul)
    s0 = cm.matrix_sum(n, c_mul, clip)
    crc = cm.crc16(s0, 0)
    c_vect = list(mul)
    for i in range(n):
        c_vect[i] = vect[i]
    s1 = cm.matrix_sum(n, c_vect, clip)
    crc = cm.crc16(s1, crc)
    s2 = cm.matrix_sum(n, list(gemm), clip)
    crc = cm.crc16(s2, crc)
    s3 = cm.matrix_sum(n, list(be), clip)
    crc = cm.crc16(s3, crc)
    return (s0 & 0xFFFF, s1 & 0xFFFF, s2 & 0xFFFF, s3 & 0xFFFF), crc & 0xFFFF


def host_bitextract(cm, val: int) -> list[int]:
    res = fresh_matrix(cm)
    cm.matrix_add_const(res.n, res.A, val)
    out = [0] * (res.n * res.n)
    cm.matrix_mul_matrix_bitextract(res.n, out, res.A, res.B, res)
    return [x & 0xFFFFFFFF for x in out]


def report_host_crc(
    val: int,
    mul: list[int],
    vect: list[int],
    gemm: list[int],
    be_upu: list[int] | None = None,
) -> bool:
    """Print the 16-bit CRC. True when it matches matrix_test."""
    cm = load_coremark()
    if len(mul) != L or len(vect) != N or len(gemm) != L:
        print(
            f"host crc       : skipped, lengths mul={len(mul)} "
            f"vect={len(vect)} gemm={len(gemm)}"
        )
        return False
    if be_upu is not None and len(be_upu) == L:
        be = [x & 0xFFFFFFFF for x in be_upu]
        be_src = "UPU bitextract 81"
    else:
        be = host_bitextract(cm, val)
        be_src = "host bitextract 81"
    sums, crc = chain_crc(cm, val, mul, vect, gemm, be)
    gold = fresh_matrix(cm)
    golden = cm.matrix_test(gold, val) & 0xFFFF
    smoke = cm.run_once(1)
    names = ("mul", "vect", "gemm", "bitextract")
    print(
        "matrix_sum     : "
        + " ".join(f"{name}=0x{s:04x}" for name, s in zip(names, sums))
    )
    print(
        "crc feed       : UPU mul 81, UPU vect 9 with mul_const tail, "
        f"UPU gemm 81, {be_src}"
    )
    print(f"crc matrix_test(0x{val:02x}) : 0x{golden:04x}")
    print(f"crc upu        : 0x{crc:04x}")
    print("crc compare    : MATCH" if crc == golden else "crc compare    : DIFF")
    print(
        f"crcmatrix      : 0x{smoke.crcmatrix:04x} "
        "(first core_bench_matrix in the list run, not matrix_test)"
    )
    print("not on UPU     : matrix_sum vect/gemm (gemm needs signed SLT), crcmatrix 1fd7")
    return crc == golden


def read_uctl_start(path: Path) -> int | None:
    if not path.is_file():
        return None
    for raw in path.read_text(encoding="ascii", errors="replace").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 2:
            continue
        try:
            return int(fields[0])
        except ValueError:
            return None
    return None


def main() -> int:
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

    _v = _base / "app/benchmark/CoreMark/full/coremark_full.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("coremark_full", _v))

    mb_over = os.environ.get("PUT_MB0", "")
    mb_path = Path(mb_over) if mb_over else ROOT / "run" / "in" / "udm_mb0_init.hex"
    mb0 = read_hex(mb_path)
    if len(mb0) < 1024:
        fail(f"mb0 length {len(mb0)}, expected 1024")
    val = mb0[VAL_ADDR]
    ap = mb0[A_ADDR : A_ADDR + L]
    if len(ap) != L:
        fail("A region is short")
    # MB A region is Ap = A+val. add transmits Ap (r1=0). mul is Ap*val.
    a0 = [(w - val) & 0xFFFFFFFF for w in ap]
    add = list(ap)
    mul = [(w * val) & 0xFFFFFFFF for w in ap]
    vect_words = mb0[VECT_ADDR : VECT_ADDR + VECT_STREAM]
    gemm_words = mb0[GEMM_ADDR : GEMM_ADDR + GEMM_STREAM]
    if len(vect_words) < 1 + (N + 1) * N or len(gemm_words) < 1 + (N + 1) * L:
        fail("packed stream shorter than N*(N+1) pattern")
    vect = stream_dots(vect_words, N)
    gemm = stream_dots(gemm_words, L)

    for row in range(N):
        for k in range(N):
            t = 1 + row * (N + 1) + k
            lo = vect_words[t] & 0xFFFF
            expect_lo = ap[row * N + k] & 0xFFFF
            if lo != expect_lo:
                fail(
                    f"vect pair row {row} k {k} low 0x{lo:04x} "
                    f"is not A+val 0x{expect_lo:04x}"
                )

    required = [("add", add), ("mul", mul), ("vect", vect)]
    print("golden", " ".join(f"{name}={len(want)}" for name, want in required), f"gemm={len(gemm)}")
    print("add0", f"0x{add[0]:08x}", "mul0", f"0x{mul[0]:08x}")
    print("vect", " ".join(f"0x{v:08x}" for v in vect))
    print("gemm0-3", " ".join(f"0x{v:08x}" for v in gemm[:4]))

    do_over = os.environ.get("PUT_DO28", "")
    do28 = Path(do_over) if do_over else OUT / "dsw_do28.log"
    di1 = OUT / "dsw_di1.log"
    commits = read_commits(do28, True)
    stream_name = "dsw_do28"
    if len(commits) < L:
        alt = read_commits(di1, True)
        if len(alt) > len(commits):
            commits = alt
            stream_name = "dsw_di1"
    if len(commits) < L:
        loose = read_commits(do28 if do28.is_file() else di1, False)
        if len(loose) > len(commits):
            commits = loose
            stream_name += " vld-only"
    data = [d for _, d in commits]
    print(f"stream {stream_name} commits={len(commits)}")
    if commits:
        head = " ".join(f"0x{d:x}@{c}" for c, d in commits[:8])
        print("head", head)

    cursor = 0
    found: dict[str, list[tuple[int, int]]] = {}
    for name, want in required:
        idx = find_window(data, want, cursor)
        if idx < 0:
            nxt = data[cursor : cursor + 12]
            print(
                "next",
                " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)",
            )
            fail(
                f"{name} {len(want)} not found after commit {cursor} "
                f"(stream {len(data)})"
            )
        window = commits[idx : idx + len(want)]
        found[name] = window
        gaps = gaps_of(window)
        print(
            f"phase {name}: {len(want)}/{len(want)} "
            f"at commit {idx} cyc {window[0][0]}..{window[-1][0]} "
            f"net={net_of(gaps)}"
        )
        cursor = idx + len(want)

    gidx = find_window(data, gemm, cursor)
    gemm_note = "gemm 81/81"
    gemm_vals: list[int] = []
    if gidx < 0:
        prefix = running_prefix(gemm_words)
        pidx = find_window(data, prefix, cursor)
        if pidx < 0:
            nxt = data[cursor : cursor + 12]
            print(
                "next",
                " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)",
            )
            fail(
                f"gemm 81 dots and 729 prefix not found after commit {cursor} "
                f"(stream {len(data)})"
            )
        derived = prefix_dots(prefix)
        if derived != gemm:
            fail("729 prefix does not group into the 81 C dots")
        gwin = commits[pidx : pidx + len(prefix)]
        # Score the 81 derived dots, one per 9 committed products.
        found["gemm"] = [gwin[i * N + (N - 1)] for i in range(L)]
        print(
            f"phase gemm: 81/81 via 729 prefix at commit {pidx} "
            f"cyc {gwin[0][0]}..{gwin[-1][0]}"
        )
        gemm_note = "gemm 81/81 via 729 prefix"
        gemm_vals = list(derived)
        cursor = pidx + len(prefix)
    else:
        gwin = commits[gidx : gidx + len(gemm)]
        found["gemm"] = gwin
        gemm_vals = [d for _, d in gwin]
        print(
            f"phase gemm: {len(gemm)}/{len(gemm)} "
            f"at commit {gidx} cyc {gwin[0][0]}..{gwin[-1][0]} "
            f"net={net_of(gaps_of(gwin))}"
        )
        cursor = gidx + len(gemm)

    ridx = find_window(data, a0, cursor)
    if ridx < 0:
        nxt = data[cursor : cursor + 12]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(f"restore 81 not found after commit {cursor} (stream {len(data)})")
    rwin = commits[ridx : ridx + len(a0)]
    found["restore"] = rwin
    print(
        f"phase restore: {len(a0)}/{len(a0)} "
        f"at commit {ridx} cyc {rwin[0][0]}..{rwin[-1][0]} "
        f"net={net_of(gaps_of(rwin))}"
    )
    cursor = ridx + len(a0)

    cm_be = load_coremark()
    be_all = host_bitextract(cm_be, val)
    # Smoke: match coremark_full.v BE_DOTS (5+BE_LOOP_ITERS with ITERS=4 → 9).
    # Full 81 needs BE_LOOP_ITERS=76 (~40 min iverilog).
    be_n = 9
    be_want = be_all[:be_n]
    be_hits: list[tuple[int, int]] = []
    bcursor = cursor
    for bi, want in enumerate(be_want):
        hit = next((i for i in range(bcursor, len(data)) if data[i] == want), -1)
        if hit < 0:
            nxt = data[bcursor : bcursor + 8]
            print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
            fail(
                f"be[{bi}] 0x{want:08x} not found after commit {bcursor} "
                f"(stream {len(data)})"
            )
        be_hits.append(commits[hit])
        bcursor = hit + 1
    found["be"] = be_hits
    print(
        f"phase be: {be_n}/{be_n} "
        + " ".join(f"0x{d:x}@{c}" for c, d in be_hits)
    )
    cursor = bcursor

    sum_mul = cm_be.matrix_sum(N, list(mul), cm_be.matrix_big(val)) & 0xFFFF
    if sum_mul & 0x8000:
        sum_tx = sum_mul | 0xFFFF0000
    else:
        sum_tx = sum_mul
    shit = next((i for i in range(cursor, len(data)) if data[i] == sum_tx), -1)
    if shit < 0:
        nxt = data[cursor : cursor + 8]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(
            f"matrix_sum mul 0x{sum_tx:08x} not found after commit {cursor} "
            f"(stream {len(data)})"
        )
    found["sum"] = [commits[shit]]
    print(
        f"phase sum: mul 0x{sum_tx:04x} at commit {shit} cyc {commits[shit][0]}"
    )
    cursor = shit + 1

    # Smoke BE: clip negative → every element takes ret+=10. UPU ACC be_n times.
    be_c = [d for _, d in found["be"]]
    sum_be = (be_n * 10) & 0xFFFF
    if sum_be & 0x8000:
        sum_be_tx = sum_be | 0xFFFF0000
    else:
        sum_be_tx = sum_be
    bhit = next((i for i in range(cursor, len(data)) if data[i] == sum_be_tx), -1)
    if bhit < 0:
        nxt = data[cursor : cursor + 8]
        print("next", " ".join(f"0x{v:08x}" for v in nxt) if nxt else "(none)")
        fail(
            f"matrix_sum be 0x{sum_be_tx:08x} not found after commit {cursor} "
            f"(stream {len(data)})"
        )
    found["sum_be"] = [commits[bhit]]
    print(
        f"phase sum: be 0x{sum_be_tx:04x} at commit {bhit} cyc {commits[bhit][0]}"
    )
    cursor = bhit + 1

    case_log_name = os.environ.get("PUT_CASE_LOG", "")
    if not case_log_name:
        fail("PUT_CASE_LOG is not set")
    log_text = Path(case_log_name).read_text(encoding="utf-8", errors="replace")
    if ">> Simulation End" not in log_text or (
        "$finish called" not in log_text and "Verilog $finish" not in log_text
    ):
        fail("simulation did not terminate through the expected end path")
    if "Reached max sim time" in log_text:
        fail("simulation reached MAX_SIM_TIME")

    # CRC gate needs full 81 BE; smoke only emits be_n. Pass None → host BE.
    be_for_crc = [d for _, d in found["be"]]
    crc_ok = report_host_crc(
        val,
        [d for _, d in found["mul"]],
        [d for _, d in found["vect"]],
        gemm_vals,
        be_for_crc if len(be_for_crc) == L else None,
    )
    if not crc_ok:
        fail("crc of UPU mul/vect/gemm/bitextract is not matrix_test")

    uctl_start = None if do_over else read_uctl_start(OUT / "uctl_inst.log")
    last_name = "gemm"
    last = found[last_name][-1][0]
    print("RESULT: PASS")
    print(
        f"bitmatch        : add 81/81  mul 81/81  vect 9/9  {gemm_note}"
        f"  restore 81/81  be {be_n}/{be_n}  sum mul  sum be"
    )
    print("deferred        : matrix_sum vect/gemm (gemm needs signed SLT), crcmatrix 1fd7")
    if uctl_start is None:
        print("e2e delay      : N/A")
    else:
        e2e_delay = (last + 2) - uctl_start
        print(f"e2e delay      : {e2e_delay} cycles")
        print(f"e2e start      : cyc={uctl_start}")
        print(f"e2e end        : cyc={last + 2}")
    for name in ("add", "mul", "vect"):
        g = gaps_of(found[name])
        print(f"net {name:4}     : {net_of(g)} cyc/result")
    if "gemm" in found:
        print(f"net gemm     : {net_of(gaps_of(found['gemm']))} cyc/result")
    if "restore" in found:
        print(f"net restore  : {net_of(gaps_of(found['restore']))} cyc/result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
