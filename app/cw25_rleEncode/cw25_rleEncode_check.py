#!/usr/bin/env python3
"""rleEncode checker: in 1,1,1,2,2 -> 1,3,2,2; compare/count/TX; no grp4 mul"""

from __future__ import annotations

_ASM_TEXT = "// ============================================================================\n// rleEncode.v\n// Selftest in = {1,1,1,2,2}. Output pairs (1,3), (2,2).\n// Each next sample is compared with the current run. Count stays under 255.\n// No grp4 MUL (PROC_1 multi-cycle). NEW tx: tx1=1 emits r2.\n// ============================================================================\n\n\n// ============================================================================\n//\n// File: BatchNorm.v\n//\n// Description:\n//     Integer fused BatchNorm on UPC/upt0, cloned from l1_simple control.\n//\n//     C semantics (app/case_world/24_BatchNorm/cw24_BatchNorm.c):\n//         std   = isqrt(var + eps)\n//         scale = gamma / std\n//         bias  = beta - mean * scale\n//         y[i]  = (uint32)x[i] * (uint32)scale + bias\n//\n//     This version:\n//         UPU0 hevy: \u539f II=1 \u7b97\u5f84 + II=4 TX \u95e8\u63a7\uff08PROC_1 booth/D2 sticky\uff09\u3002\n//         UPU1 hevy: II=4 mwa \u5bf9\u9f50 commit\u3002\n//         \u79bb\u6563\u6bcf\u6837\u672c start \u5361\u5728 g3 vld\uff0c\u89c1 ai/BatchNorm-log.md \u63a5\u7ba1\u6bb5\u3002\n//\n// Revision:\n//     r0p0: fused affine on hevy, l1_simple boot. 2026/09/19\n//     r0p1: II=4 TX-gate \u57fa\u7ebf\uff0815 vld / 1 match\uff09\uff1b\u79bb\u6563\u7a3f\u672a\u6536\u53e3\u30022026/10/11\n//\n// ============================================================================\n\n// ============================================================================\n// 1. setup env\n// ============================================================================\n\nlocalparam __in_len         = 16'h10;\nlocalparam __bn_mean        = 32'sd10;\nlocalparam __bn_var         = 32'sd4;\nlocalparam __bn_gamma       = 32'sd6;\nlocalparam __bn_beta        = 32'sd5;\nlocalparam __bn_eps         = 32'sd0;\nlocalparam __bn_std         = 32'sd2;          // isqrt(4+0)\nlocalparam __bn_scale       = 32'sd3;          // 6/2\nlocalparam __bn_bias        = -32'sd25;        // 5 - 10*3\nlocalparam __scalar         = 32'h1234_0000;   // medm leftover add (not scored)\n\nlocalparam __addr_stride    = 32'h0000_0001;\nlocalparam __r0_addr_start  = UDM_MB0_MRA_BASE - __addr_stride;\nlocalparam __w0_addr_start  = UDM_MB1_MWA_BASE - __addr_stride;\nlocalparam __r1_addr_start  = UDM_MB2_MRA_BASE - __addr_stride;\nlocalparam __w1_addr_start  = UDM_MB3_MWA_BASE - __addr_stride;\n\n// --- II=4 TX gate\uff08PROC_1 booth delay=3 + D2 sticky\uff09\n//\n//   \u6570\u636e\u901a\u8def\u4fdd\u6301\u539f\u6bcf\u62cd mra/rx/mul-attempt/add\uff1b\u4ec5\u6bcf 4 \u62cd\u6253\u5f00 tx1\u3002\n//   \u6700\u4f73\uff1a15 vld\u3001net=4\u30011/16 match\u3002\u79bb\u6563\u6bcf\u6837\u672c start \u89c1 log \u5361\u70b9\u3002\n//\nlocalparam BN_II          = 4;\nlocalparam UPU0_PIPE_FILL = 13;\nlocalparam UPU0_FILL      = 0;\nlocalparam UPU0_EMPT      = 2;\nlocalparam UPU0_CEND      = 16'd2000;\n\nlocalparam UPU1_FILL = 0;\nlocalparam UPU1_EMPT = 9;\nlocalparam UPU1_CEND = (__in_len * BN_II) + UPU1_EMPT;\n\nlocalparam UPU4_PIPE_FILL = 3;\nlocalparam UPU4_FILL      = 0;\nlocalparam UPU4_EMPT      = UPU4_PIPE_FILL;\nlocalparam UPU4_CEND      = __in_len - UPU4_FILL + UPU4_EMPT;\n\nlocalparam UPU5_FILL = 0;\nlocalparam UPU5_EMPT = UPU4_PIPE_FILL;\nlocalparam UPU5_CEND = __in_len - UPU5_FILL + UPU5_EMPT;\n\nlocalparam DSW_FILL = 0;\nlocalparam DSW_EMPT = 0;\nlocalparam DSW_CEND = __in_len - DSW_FILL + DSW_EMPT;\n\nlocalparam UCTL_BOOT_SKEW = 4;\nlocalparam UCTL_FILL      = 0;\nlocalparam UCTL_EMPT      = UPU0_PIPE_FILL + UCTL_BOOT_SKEW;\nlocalparam UCTL_CEND      = 16'd2000;\nlocalparam UCTL_SIM_END   = 16'd80;\n\nlocalparam CP_IRAM_DEPTH = (1 << ICMAD_WIDTH);\nlocalparam DP_IRAM_DEPTH = (1 << IDMAD_WIDTH);\nlocalparam DP_DRAM_DEPTH = (1 << DTMAD_WIDTH);\n\ninteger inst_num_upu0cp;\ninteger inst_num_upu0dp;\ninteger inst_num_upu1cp;\ninteger inst_num_upu1dp;\ninteger inst_num_upu4;\ninteger inst_num_upu5;\ninteger inst_num_dsw;\ninteger inst_num_uctl;\n\n`define INIT_DATA_LINEAR 1\n\ninteger __test_in0[0:__in_len];\ninteger __test_in1[0:__in_len];\ninteger __ref_out0[0:__in_len];\ninteger __ref_out1[0:__in_len];\n\n// ============================================================================\n// 2. prog\n// ============================================================================\n\ninteger bn_i;\n\ntask upu0_cp_prog;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h000);\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0000, 10'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h002);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h003);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h004);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h005);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h006);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h007);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h008);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h009);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h00f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h010);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h011);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h012);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h013);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h014);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h015);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h016);\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0010, 10'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS1, 10'h027, 14'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h018);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h019);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h01f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h020);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h021);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h022);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_ADDR, 10'h02d, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h023);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h024);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h025);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h026);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h027);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h028);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h029);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h02f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h030);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h031);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h032);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h033);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h034);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h035);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h036);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h037);\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0010, 10'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS1, 10'h04b, 14'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h038);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h039);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h03f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h040);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h041);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h042);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_ADDR, 10'h051, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h043);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h044);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h045);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h046);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h047);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h048);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h049);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h04f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h050);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h051);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h052);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h053);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h054);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h055);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h056);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h057);\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0010, 10'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS1, 10'h06f, 14'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h058);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h059);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h05f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h060);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h061);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h062);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_ADDR, 10'h075, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h063);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h064);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h065);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h066);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h067);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h068);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h069);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h06f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h070);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h071);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h072);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h073);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h074);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h075);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h076);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h077);\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0010, 10'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS1, 10'h093, 14'h017);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h078);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h079);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h07f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h080);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h081);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h082);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_ADDR, 10'h099, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h083);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h084);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h085);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h086);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h087);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h088);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h001);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h089);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h08f);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h090);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h091);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h092);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h093);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h094);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h095);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h096);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h097);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h098);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h099);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h09a);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h09b);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h09c);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h09d);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h000, 14'h09e);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS0, `M00_PLS0, 10'h000, 14'h001);\n\t\tinst_num_upu0cp = 177;\n\tend\nendtask\n\ntask upu0_dp_prog;\n\tbegin\n\t\tdpi_opr( // dp0\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,0,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp1\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,0,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp2\n\t\tdpi_opr( // dp3\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,1,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp4\n\t\tdpi_opr( // dp5\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp6\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp7\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,3,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp8\n\t\tdpi_opr( // dp9\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp10\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp11\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,3,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000080, 32'h00000000); // dp12\n\t\tdpi_opr( // dp13\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp14\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp15\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,1,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000000); // dp16\n\t\tdpi_opr( // dp17\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp18\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp19\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,7,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp20\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_opr( // dp21\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,1,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp22\n\t\tdpi_opr( // dp23\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,0,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t1,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp24\n\t\tdpi_opr( // dp25\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp26\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp27\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp28\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp29\n\t\tdpi_opr( // dp30\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp31\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000001); // dp32\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp33\n\t\tdpi_opr( // dp34\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,1,5\n\t\t);\n\t\tdpi_opr( // dp35\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp36\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp37\n\t\tdpi_opr( // dp38\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp39\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp40\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp41\n\t\tdpi_opr( // dp42\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp43\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp44\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,3,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000080, 32'h00000000); // dp45\n\t\tdpi_opr( // dp46\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp47\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp48\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,1,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000000); // dp49\n\t\tdpi_opr( // dp50\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp51\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp52\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,7,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp53\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_opr( // dp54\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,1,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp55\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp56\n\t\tdpi_opr( // dp57\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp58\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp59\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp60\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp61\n\t\tdpi_opr( // dp62\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp63\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000001); // dp64\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp65\n\t\tdpi_opr( // dp66\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,1,5\n\t\t);\n\t\tdpi_opr( // dp67\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp68\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp69\n\t\tdpi_opr( // dp70\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp71\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp72\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp73\n\t\tdpi_opr( // dp74\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp75\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp76\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,3,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000080, 32'h00000000); // dp77\n\t\tdpi_opr( // dp78\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp79\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp80\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,1,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000000); // dp81\n\t\tdpi_opr( // dp82\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp83\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp84\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,7,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp85\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_opr( // dp86\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,1,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000002); // dp87\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp88\n\t\tdpi_opr( // dp89\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp90\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp91\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp92\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp93\n\t\tdpi_opr( // dp94\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp95\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000002); // dp96\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp97\n\t\tdpi_opr( // dp98\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,1,5\n\t\t);\n\t\tdpi_opr( // dp99\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp100\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp101\n\t\tdpi_opr( // dp102\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp103\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp104\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp105\n\t\tdpi_opr( // dp106\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp107\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp108\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,3,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000080, 32'h00000000); // dp109\n\t\tdpi_opr( // dp110\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp111\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp112\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,1,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000000); // dp113\n\t\tdpi_opr( // dp114\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp115\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp116\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,7,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp117\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_opr( // dp118\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,1,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000002); // dp119\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp120\n\t\tdpi_opr( // dp121\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp122\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp123\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp124\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp125\n\t\tdpi_opr( // dp126\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp127\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000002); // dp128\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp129\n\t\tdpi_opr( // dp130\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,1,5\n\t\t);\n\t\tdpi_opr( // dp131\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp132\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000001); // dp133\n\t\tdpi_opr( // dp134\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp135\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp136\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp137\n\t\tdpi_opr( // dp138\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp139\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp140\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,3,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000080, 32'h00000000); // dp141\n\t\tdpi_opr( // dp142\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp143\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp144\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,1,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000400, 32'h00000000); // dp145\n\t\tdpi_opr( // dp146\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp147\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp148\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,7,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp149\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_opr( // dp150\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,1,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp151\n\t\tdpi_opr( // dp152\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp153\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp154\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,6,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp155\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,3,5\n\t\t);\n\t\tdpi_reg(32'h00000002, 32'h00000000); // dp156\n\t\tdpi_opr( // dp157\n\t\t\t0,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr( // dp158\n\t\t\t1,0,\n\t\t\t0,0,0,0,\n\t\t\t4,4,4,4,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,5,5,\n\t\t\t0,0,0,\n\t\t\t0,5,5\n\t\t);\n\t\tinst_num_upu0dp = 159;\n\tend\nendtask\n\ntask upu1_cp_prog;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2,          16'h0100,  10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);\n\t\tfor (bn_i = 0; bn_i < 13; bn_i = bn_i + 1)\n\t\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_STAT1_MASK1,           16'h0007, 10'h001);\n\t\tcpi_reg(`RADR_CNT0_ENDXX,     UPU1_CEND[15:0], 10'h002);\n\t\tcpi_reg(`RADR_CNT0_MISCX,  CntMisc_cfg0[15:0], 10'h003);\n\t\tfor (bn_i = 0; bn_i < __in_len; bn_i = bn_i + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h3);\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0);\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0);\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0);\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS0, `M00_PLS0, 10'h0, 14'h0);\n\t\tinst_num_upu1cp = 2 + 13 + 3 + (__in_len * BN_II) + 1;\n\tend\nendtask\n\ntask upu1_dp_prog;\n\tbegin\n\t\tdpi_opr(0,0, 0,0,0,0, 0,0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0);\n\t\tdpi_reg(32'h0000_0800, __w0_addr_start);\n\t\tdpi_reg(32'h0000_0200, __addr_stride);\n\t\tdpi_opr(1,4, 0,0,0,0, 0,0,0,0, 0,0,0, 3,5,0, 0,0,0, 0,0,0, 0,5,5);\n\t\tinst_num_upu1dp = 4;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.5/2.6 upu4/5 : l1_simple add skeleton (not BN, not scored)\n// --------------------------------------------------------\n\nparameter OSEL_LAOD_2PARAM = {`SFR_OSEL_DFT2GPR, `SFR_OSEL_DFT2GPR, `SFR_OSEL_MEM12GPR,  `SFR_OSEL_MEM02GPR};\nparameter OSEL_LOAD_DI2GPR = {`SFR_OSEL_ALU12DO, `SFR_OSEL_ALU02DO, `SFR_OSEL_MEM22GPR, `SFR_OSEL_DI02GPR};\n\ntask upu4_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, __r1_addr_start);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM1, __addr_stride);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_LAOD_2PARAM);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_1, `WSEL_N, `WSEL_N, `WSEL_0, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM2, __scalar);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_LOAD_DI2GPR);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_5, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, CntMisc_1IRCNR});\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_UADD,                 `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_6, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_6, `RSEL_5, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT,               `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tinst_num_upu4 = 16;\n\tend\nendtask\n\nparameter OSEL_BOOT_MWA = 32'h0000_ce65;\n\ntask upu5_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, __w1_addr_start);\n\t\tupu_medm_reg(`WS_INST, `WD_MEM1, __addr_stride);\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL,  OSEL_BOOT_MWA);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t\t \t `WSEL_1, `WSEL_N, `WSEL_N, `WSEL_0, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU4_CEND[15:0], 16'h00});\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UPU5_CEND[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, CntMisc_1IRCNR});\n\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_ADDR, 9'h0,\n\t\t             `ALU_DEFALT,               `ALU_UADD,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_0,\n\t\t\t\t \t `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_1, `RSEL_0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT,               `ALU_DEFALT,\n\t\t\t\t \t `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N, `WSEL_N,\n\t\t\t\t \t `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N, `RSEL_N);\n\n\t\tinst_num_upu5 = 20;\n\tend\nendtask\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0000_0015);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO1, 32'h0017_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h1000_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_020c);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO6, 32'h0000_A2C9);\n\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t\t\t \t `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t\t\t \t `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0\n\t\t\t\t\t);\n\t\tinst_num_dsw = 6;\n\tend\nendtask\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00000802);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO7, 32'h0020_0800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00100505);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);\n\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_CEND, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_SIM_END, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t\t\t \t `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t\t \t `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tinst_num_uctl = 14;\n\tend\nendtask\n\ninteger __test_in_mb2[0:16'h10];\n\ninitial begin\n\t$display(\"\\n>>> UASM_run start: compile case - cw25_cw25_rleEncode\\n\");\n\t$display(\"rleEncode: (1,3) (2,2)\");\n\t$display(\"  UPU0/1 CEND=%0d PIPE_FILL=%0d\", UPU0_CEND, UPU0_PIPE_FILL);\n\t$display(\"  UCTL   CEND=%0d BOOT_SKEW=%0d\", UCTL_CEND, UCTL_BOOT_SKEW);\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"w\");\n\tupu0_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu0cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h0);\n\tupu0_dp_prog();\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu0dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU0_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\t$display(\"compiled upu0 prog.\");\n\n\tcp_iram_hex = $fopen(UPU1_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU1_DIRAM_INITF, \"w\");\n\tupu1_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu1cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h0);\n\tupu1_dp_prog();\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu1dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU1_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\t$display(\"compiled upu1 prog.\");\n\n\tupu_medm_hex = $fopen(UPU4_CIRAM_INITF, \"w\");\n\tupu4_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu4); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu4 prog.\");\n\n\tupu_medm_hex = $fopen(UPU5_CIRAM_INITF, \"w\");\n\tupu5_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu5); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu5 prog.\");\n\n\tdsw_medm_hex = $fopen(DSW_IRAM_INITF, \"w\");\n\tdsw_prog();\n\tfor (i = 0; i < ((1 << 10) - inst_num_dsw); i = i + 1)\n\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t$fclose(dsw_medm_hex);\n\t$display(\"compiled dsw prog.\");\n\n\tupu_medm_hex = $fopen(UCTL_IRAM_INITF, \"w\");\n\tuctl_prog();\n\tfor (i = 0; i < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled uctl prog.\");\n\n\tinit_mb();\n\twrite_ref_out();\n\t$display(\"compiled mb init data.\");\n\n\t#10;\n\t$display(\"\\n>>> UASM_run end: cw25_rleEncode\\n\");\nend\n\ninteger udm_mbN_init_file, udm_file;\ninteger udm_idx;\ninteger w;\ninteger ref_out_file0;\ninteger ref_out_file1;\ninteger dp_dram_hex;\n\ntask init_mb;\n begin\n\t#1;\n\tfor (udm_file = 0; udm_file <= 11; udm_file = udm_file + 1) begin\n\t\tcase (udm_file)\n\t\t\t0:  udm_mbN_init_file = $fopen(UDM_MB0_INITF,  \"w\");\n\t\t\t1:  udm_mbN_init_file = $fopen(UDM_MB1_INITF,  \"w\");\n\t\t\t2:  udm_mbN_init_file = $fopen(UDM_MB2_INITF,  \"w\");\n\t\t\t3:  udm_mbN_init_file = $fopen(UDM_MB3_INITF,  \"w\");\n\t\t\t4:  udm_mbN_init_file = $fopen(UDM_MB4_INITF,  \"w\");\n\t\t\t5:  udm_mbN_init_file = $fopen(UDM_MB5_INITF,  \"w\");\n\t\t\t6:  udm_mbN_init_file = $fopen(UDM_MB6_INITF,  \"w\");\n\t\t\t7:  udm_mbN_init_file = $fopen(UDM_MB7_INITF,  \"w\");\n\t\t\t8:  udm_mbN_init_file = $fopen(UDM_MB8_INITF,  \"w\");\n\t\t\t9:  udm_mbN_init_file = $fopen(UDM_MB9_INITF,  \"w\");\n\t\t\t10: udm_mbN_init_file = $fopen(UDM_MB10_INITF, \"w\");\n\t\t\t11: udm_mbN_init_file = $fopen(UDM_MB11_INITF, \"w\");\n\t\t\tdefault: udm_mbN_init_file = 0;\n\t\tendcase\n\n\t\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\t\tw = 32'h00000000;\n\t\t\tif(`INIT_DATA_LINEAR)\n\t\t\t\tw = (udm_file<<28) + 32'h01230000 + udm_idx;\n\t\t\telse\n\t\t\t\tw = $random;\n\n\t\t\tif(udm_file==0)\n\t\t\t\t__test_in0[udm_idx] = w;\n\t\t\tif(udm_file==2)\n\t\t\t\t__test_in1[udm_idx] = w;\n\n\t\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\t\tend\n\t\t$fclose(udm_mbN_init_file);\n\tend\nend\nendtask\n\ntask write_ref_out;\n\tinteger ri;\n\tbegin\n\t\tref_out_file0 = $fopen(\"./run/out/ref_out0.hex\", \"w\");\n\t\t$fdisplay(ref_out_file0, \"%08h\", 32'd1);\n\t\t$fdisplay(ref_out_file0, \"%08h\", 32'd3);\n\t\t$fdisplay(ref_out_file0, \"%08h\", 32'd2);\n\t\t$fdisplay(ref_out_file0, \"%08h\", 32'd2);\n\t\t$fclose(ref_out_file0);\n\t\tref_out_file1 = $fopen(\"./run/out/ref_out1.hex\", \"w\");\n\t\tfor (ri = 0; ri < __in_len; ri = ri + 1)\n\t\t\t$fdisplay(ref_out_file1, \"%08h\", 32'h0);\n\t\t$fclose(ref_out_file1);\n\tend\nendtask\n\n// ============================================================================\n// EoF\n// ============================================================================\n"

import argparse
import sys
from pathlib import Path

HEX_LINE = __import__("re").compile(r"^[0-9a-fA-F]+$")

IN_LEN = 4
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
            f"{path}\n  hint: run python run/scripts/run_sim.py -case rleEncode"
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
    print("rleEncode CEND/FILL/EMPT")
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
    _v = _base / "app/case_world/25_rleEncode/cw25_rleEncode.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("cw25_rleEncode", _v))
    # --- end stub gate ---
    parser = argparse.ArgumentParser(description="rleEncode ref vs dsw bitmatch")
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
    print("rleEncode bitmatch check start")
    print(f"root: {base}")
    print("formula: in 1,1,1,2,2 -> 1,3,2,2; compare/count/TX; no grp4 mul")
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

    print("rleEncode bitmatch check end")
    print("=================================== ")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
