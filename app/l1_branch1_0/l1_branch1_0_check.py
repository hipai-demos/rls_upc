_ASM_TEXT = "\n// ============================================================================\n//  EVIDENCE STATUS: pending \u2014 fork of 3_branch1, mul->add, 2026/10/11\n// ============================================================================\n//\n// File: l1_branch1_0.v\n//\n// Description:\n//     test case l1_branch1_0 \u2014 dual-UPU II=4 consumer, add+branch\n//\n//     \u529f\u80fd\uff1a\n//         \u539f\u751f C \u8bed\u4e49\uff08\u76f8\u5bf9 3_branch1\uff1a\u4e58\u6cd5\u6539\u4e3a\u52a0\u6cd5\uff09\uff1a\n//             for (i = 0; i < len; i++) {\n//                 uint32_t v = A[i] + c;\n//                 if (v > t) v = SAT;\n//                 A[i] = v;\n//             }\n//\n//         c \u662f\u7f16\u8bd1\u671f\u53c2\u6570\uff0c\u5f53\u524d\u914d\u7f6e\u4e3a 2\u3002\n//         \u6bd4\u8f83\u7528\u7b49\u4ef7\u5f0f A > (t-c) \u21d4 A+c > t\uff1bN \u8def\u5199\u56de A+c\uff08grp3 \u5355\u5468\u671f\u52a0\uff09\u3002\n//\n//     \u672c\u7248\u672c\u62c6\u89e3\uff1a\n//         UPU1 \u5730\u5740 producer\uff1aissue/bubble\uff0cMRA II=2\u3002\n//         UPU0 branch consumer\uff1arx1=UDM.p0.mrd\uff1bgrp3 \u7b97 A+c\uff1bgrp0 \u6bd4\u8f83 A vs (t-c)\u3002\n//         UPU0 CP\uff1acp18-22 steady II=4\uff08CAPTURE/SETUP/COMPUTE+BF / N|Y\uff09\u3002\n//         UPU0 tx1 -> UDM.p1.mwd\u3002\n//\n//     \u5f53\u524d\u6392\u62cd\uff1a\n//         1. UCTL \u540c\u65f6\u542f\u52a8 UPU0\u3001UPU1 \u548c DSW\u3002\n//         2. UPU1 dp4(issue)/dp5(bubble) \u53d1\u5730\u5740\u3002\n//         3. UPU0 \u521d\u59cb\u5316 t-c / c / SAT / mask \u540e\u8fdb\u5165 consumer\u3002\n//         4. warm-up \u540e cp18-22 \u7a33\u6001\u5199\u56de\uff0c\u76ee\u6807\u51c0\u541e\u5410 4 cyc/result\u3002\n//         5. UCTL drain \u540e SIM_END\u3002\n//\n//     medm: additive UPU4 PRMT sidecar (hevy unchanged). 2026/11/01\n// Revision:\n//     r0p0: fork 3_branch1\uff1b\u6e90\u8bed\u4e49 *c -> +c\uff1b\u6bd4\u8f83\u95e8\u9650\u6539 t-c\u3002 Agent, 2026/10/11\n//\n// ============================================================================\n\n// ============================================================================\n// 1. setup env\n// ============================================================================\n\n// Case-level compile-time configuration. BRANCH1_LEN is consumed by the\n// producer program generator, reference generator, and UCTL end window.\nlocalparam integer BRANCH1_LEN = 32;\nlocalparam integer BRANCH1_C   = 2;\nlocalparam integer __in_len    = BRANCH1_LEN;\nlocalparam integer UCTL_RUN_END = 12;\n// A+c\uff1agrp3 \u5355\u5468\u671f\u52a0\uff1b\u6bd4\u8f83\u7528 A>(t-c)\uff0c\u4e0e l1_simple \u52a0\u6cd5\u540c\u5c5e grp \u4e00\u62cd\u5199\u56de\nlocalparam integer UCTL_PIPE_ALIGN = 0; // warm-up=4 \u5df2\u9f50\uff1b\u518d\u6309 extra \u5fae\u8c03\nlocalparam integer BRANCH1_II = 6; // capture \u2192 setup \u2192 move \u2192 settle \u2192 compute/BF \u2192 N|Y\nlocalparam integer UCTL_SIM_END = (BRANCH1_II * BRANCH1_LEN) - UCTL_RUN_END + UCTL_PIPE_ALIGN;\ninteger __addr_start  = 32'h0000_0010;\ninteger __addr_stride = 32'h0000_0001;\ninteger __r_addr_start = UDM_MB0_MRA_BASE + 32'h10 - 32'h1; // legacy UPU0 address state; active MRA owner is UPU1\ninteger __input_base  = 32'h0000_00FA; // 250+i\uff1b\u4e0e t=0x102 \u5728 i\u22487 \u5904\u5206\u754c\ninteger __scalar_c    = BRANCH1_C;\ninteger __scalar_t    = 32'h0000_0102; // t\uff1bsat when A+c > t\ninteger __scalar_t_minus_c = 32'h0000_0100; // A > (t-c) \u21d4 A+c > t\ninteger __scalar_sat  = 32'h5555_FFFF;\n\n// Compact UPU0 control-flow labels. Fall-through selects the N path.\n// warm-up=4\uff1aFIFO\u22481\uff1bsettle \u5bf9\u9f50 branch1 ALIGN\uff0c\u8ba9\u6bd4\u8f83\u6e90\u7a33\u5b9a\u540e\u518d BF\nlocalparam [9:0] UPU0_CP_STEADY   = 10'h012; // cp18 capture\nlocalparam [9:0] UPU0_CP_STEADY_Y = 10'h018; // cp24 N commit\n\n// DP rows used by the compact consumer control flow.\nlocalparam [13:0] UPU0_DP_N       = 14'h00c;\nlocalparam [13:0] UPU0_DP_Y       = 14'h00d;\nlocalparam [13:0] UPU0_DP_CAPTURE = 14'h00e;\nlocalparam [13:0] UPU0_DP_SETUP   = 14'h00f;\nlocalparam [13:0] UPU0_DP_MOVE    = 14'h010;\nlocalparam [13:0] UPU0_DP_SETTLE  = 14'h011;\nlocalparam [13:0] UPU0_DP_COMPUTE = 14'h012;\n\n// Keep generated CP/DP images at the common 64-row minimum.\nlocalparam integer IRAM_MIN_ROWS = 64;\nlocalparam integer UPU0_CP_USED  = 25; // cp0..cp24\nlocalparam integer UPU0_DP_USED  = 19;\nlocalparam integer UPU1_CP_USED  = 12 + (6 * BRANCH1_LEN); // II=6 \u5339\u914d consumer\nlocalparam integer UPU1_DP_USED  = 7;\nlocalparam [9:0] UPU1_CP_IDLE    = UPU1_CP_USED - 1;\n\n// These counter writes are retained only to preserve the validated launch timing;\n// active termination is owned by the UCTL run/drain window.\ninteger __cnt0_end = 16'h0080;\ninteger CntMisc_cfg0_hold = {\n\t8'h1,    //   step : 1\n\t1'b0,    //  incr? : y\n\t1'b1,    // en_sel : reg\n\t1'b1,    // en_reg : 1\n\t2'b00,   // ev_sel : ~clk\n\t1'b0,    //   wrap : no\n\t1'b0,    //   stop : 0\n\t1'b0     //    run : 0 (do not count during prologue)\n};\n\n// in memory\ninteger __test_in[0:2**10-1];\ninteger __ref_out[0:BRANCH1_LEN-1];\n\n// ============================================================================\n// 2. prog\n// ============================================================================\n\n// \u6587\u4ef6\u4fdd\u7559\u5386\u53f2\u4e0a\u7684 consumer-first \u5b9a\u4e49\u987a\u5e8f\uff1b\u771f\u5b9e\u503c\u6d41\u4e3a\uff1a\n// UPU1(address producer) -> UDM/DSW -> UPU0(add/branch consumer) -> DSW/UDM\u3002\n\n// --------------------------------------------------------\n// 2.1 upu0_cp: branch consumer control\n//     \u529f\u80fd\uff1a\u7b49\u5f85 start\u3001\u521d\u59cb\u5316 DP \u884c\uff0c\u5e76\u8c03\u5ea6\u52a0\u6cd5\u6bd4\u8f83\u3001N/Y \u5206\u652f\u53ca\u63d0\u4ea4\u3002\n//     \u8f93\u5165\uff1astat_ext[0](start)\uff1bgrp0 neg \u8868\u793a A[i] > (t-c) \u5373 (A[i]+c)>t\u3002\n//     \u8f93\u51fa\uff1aUPU0 DP \u884c\u53d1\u5c04\u987a\u5e8f\uff1bsteady control \u4e3a cp20(BF)+cp21/22(commit)\u3002\n//     \u5bf9\u9f50\uff1acp14-cp17 warm-up\uff1bcp18-22 II=4 steady\u3002\n//     \u8def\u5f84\uff1agrp0 status -> CP BF -> N/Y DP commit\u3002\n// --------------------------------------------------------\n\ntask upu0_cp_prog;\n\tbegin\n\t\t// --- 1. sync ---\n\n\t\tcpi_reg(`RADR_STAT1_MASK2,          16'h0100,  10'h000);          // cp0-reg: MASK1[4]=stat_ext[0]\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);   // cp1-pcs: sync\n\n\t\t// --- 2. init dp0-dp7 + cnt cfg (run=0) ---\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h000); // cp2: initialize dp0\n\t\tcpi_reg(`RADR_CNT0_START,           16'h0000, 14'h001);            // cp3: timing-preserving legacy counter setup\n\t\tcpi_reg(`RADR_CNT0_ENDXX,    __cnt0_end[15:0], 14'h002);            // cp4\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h000); // cp5: dp0\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h1, 14'h001); // cp6: dp1\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h2, 14'h002); // cp7: dp2\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h3, 14'h003); // cp8: dp3\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h4, 14'h004); // cp9: dp4\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h5, 14'h005); // cp10: dp5\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h6, 14'h006); // cp11: dp6\n\t\tcpi_reg(`RADR_CNT0_MISCX,  CntMisc_cfg0_hold[15:0], 14'h007);      // cp12: preserve validated launch alignment\n\n\t\t// --- 3. arm mask\uff1bwarm-up \u4e0d sel rx\uff0c\u907f\u514d\u5403\u6389\u9996\u9879 ---\n\n\t\tcpi_reg(`RADR_STAT1_MASK1, 16'h0020, 14'h009); // cp13\n\t\t// warm-up=4\uff1a\u5bf9\u9f50\u9996 MRD\uff0cFIFO\u22481\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h009); // cp14\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h009); // cp15\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h009); // cp16\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_ADDR, UPU0_CP_STEADY, 14'h009); // cp17\n\n\t\t// --- 4. steady II=6\uff1a\u53cc\u62cd rx \u2192 MOVE \u2192 SETTLE \u2192 COMPUTE\uff1bBF\uff1aneg=0\u2192N\n\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, UPU0_DP_CAPTURE);             // cp18\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, UPU0_DP_SETUP);               // cp19\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, UPU0_DP_MOVE);                // cp20\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, UPU0_DP_SETTLE);              // cp21\n\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, UPU0_CP_STEADY_Y, UPU0_DP_COMPUTE); // cp22\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_ADDR, UPU0_CP_STEADY, UPU0_DP_Y);         // cp23 neg: SAT\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_ADDR, UPU0_CP_STEADY, UPU0_DP_N);         // cp24 !neg: A+c\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.2 upu0_dp: branch consumer datapath\n//     \u529f\u80fd\uff1a\u63a5\u6536 A[i]\uff0c\u8ba1\u7b97 A[i]+c\uff0c\u5e76\u8f93\u51fa\u548c\u6216 SAT\u3002\n//     \u8f93\u5165\uff1ar0=t-c\uff1br9=c\uff1br3=mask\uff1br6=SAT\uff1brx1=UDM.p0.mrd\uff1b\u5730\u5740\u7531 UPU1 \u72ec\u7acb\u4ea7\u751f\u3002\n//     \u8f93\u51fa\uff1atx1 -> UDM.p1.mwd\uff1bUPU0 tx0 \u672a\u8fde\u63a5\u5230\u5f53\u524d MRA \u8def\u7531\u3002\n//     \u5bf9\u9f50\uff1adp14 capture\uff0cdp15 setup\uff0cdp16 compute(add+cmp)\uff0cdp12/13 \u63d0\u4ea4\uff0cII=4\u3002\n//     \u8def\u5f84\uff1aUDM.p0.mrd -> DSW -> upu0.rx1\uff1bupu0.tx1 -> DSW -> UDM.p1.mwd\u3002\n// --------------------------------------------------------\n\ntask upu0_dp_prog;\n\tbegin\n\t\t// ====================================================================\n\t\t// dp0-dp9  init (10 beats)\n\t\t// ====================================================================\n\n\t\tdpi_reg(32'h0000_0001, __scalar_t_minus_c[31:0]); // dp0: r0 = t-c\uff08\u4e0e A \u6bd4\u8f83\uff09\n\t\tdpi_reg(32'h0000_0008, 32'hffff_ffff);            // dp1: r3 = mask\n\t\tdpi_reg(32'h0000_0040, __scalar_sat[31:0]);       // dp2: r6 = SAT\n\t\tdpi_reg(32'h0000_0080, 32'h0000_0000);            // dp3: r7 = 0\n\t\tdpi_reg(32'h0000_0010, 32'h0000_0000);            // dp4: r4 = 0\n\t\tdpi_reg(32'h0000_0200, __scalar_c[31:0]);         // dp5: r9 = c\uff08grp3 \u52a0\u6570\uff09\n\t\tdpi_reg(32'h0000_0400, 32'h0000_0000);            // dp6: r10 = 0\uff08SETUP \u88c5\u5165 A\uff09\n\n\t\t// dp7-dp9: warmup bubble \u2014 \u4fdd\u6301 r9=c\uff0c\u4e0d\u505a\u5730\u5740\u7d2f\u52a0\uff08MRA \u7531 UPU1 \u8d1f\u8d23\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // grp3 keep\uff1a\u4fdd\u62a4 r9=c\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\n\t\t// ====================================================================\n\t\t// dp10-dp16 consumer primitives; active kernel uses dp11-dp16\n\t\t// ====================================================================\n\n\t\t// dp10: legacy capture helper\uff08active kernel \u7528 dp14\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,1,2,  // r29=rx1\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // \u4fdd\u62a4 r9=c\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,3,\n\t\t\t\t1,5,3\n\t\t);\n\n\t\t// dp11: legacy hold\n\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5\n\t\t);\n\n\t\t// dp12: N commit \u2014 tx1=r11(A+c)\uff1b\u4e0a\u4e00\u62cd compute \u5df2\u5199\u51fa r11\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t4,0,      // N: tx1=r11\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,4,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // grp3 keep\uff1ar9=c\uff0cr11=A+c\n\t\t\t\t1,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5\n\t\t);\n\n\t\t// dp13: Y commit \u2014 tx1=r8(SAT)\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t3,0,      // Y: tx1=r8\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,4,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5,    // grp2: r6>>r7 -> r8(SAT)\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5\n\t\t);\n\n\t\t// dp14 CAPTURE\uff1a\u9996\u62cd rx\uff08\u5e38 vld=0\uff0cD5\uff09\uff1b\u8fde\u7eed\u7b2c\u4e8c\u62cd\u5728 SETUP\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,1,2,  // r29=rx1\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // \u4fdd\u62a4 r9=c\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\n\t\t// dp15 SETUP\uff1a\u7b2c\u4e8c\u62cd\u8fde\u7eed rx \u2192 \u62cd\u672b r29 \u5e26\u6709\u6548 A\uff08rd_d1\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,1,2,  // \u518d\u53d6 rx1\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // \u4fdd\u62a4 r9=c\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\n\t\t// dp16 MOVE\uff1a\u62cd\u521d r29(\u6709\u6548 A) \u2192 r1/r10\uff1b\u907f\u5f00 SHFT \u540c\u62cd\u9677\u9631\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,4,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,3,    // r10 <- r29(A)\uff1br9=KEEP(c)\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,3     // r1 <- r29(A)\n\t\t);\n\n\t\t// dp17 SETTLE\uff1a\u4fdd\u6301 r9=c\u3001r10/r1=A\uff08\u5bf9\u9f50 branch1 ALIGN \u62cd\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,4,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5\n\t\t);\n\n\t\t// dp18 COMPUTE\uff1a\u62cd\u521d\u7a33\u5b9a\u540e r11=c+A\uff1b\u6bd4\u8f83 A vs (t-c)\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t4,5,4,2,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,    // KEEP \u2192 r11=c+A\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t1,5,5     // r0 vs r1 \u2192 neg\n\t\t);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.3 upu1 producer: configured-length address issue/bubble stream\n//     \u529f\u80fd\uff1a\u72ec\u5360 UDM.p0.mra \u5730\u5740\u4ea7\u751f\uff1b\u6bcf\u4e2a\u8f93\u5165\u53ea\u53d1\u51fa\u4e00\u6b21\u8bf7\u6c42\u3002\n//     \u8f93\u5165\uff1aBRANCH1_LEN\u3001__addr_start\u3001__addr_stride \u548c stat_ext[0](start)\u3002\n//     \u8f93\u51fa\uff1atx0 \u5730\u5740\u6d41 -> DSW di3 -> UDM.p0.mra do26\u3002\n//     \u5bf9\u9f50\uff1adp4 issue\u3001dp5 advance/bubble\uff0cMRA II=2\uff1b\u7ed3\u675f\u540e\u505c\u5728 UPU1_CP_IDLE\u3002\n//     \u72b6\u6001\uff1ar11=\u5f53\u524d\u5730\u5740\uff0cr10=stride\uff0cr9=\u4e24\u62cd\u76f8\u4f4d\u3002\n// --------------------------------------------------------\n\ntask upu1_cp_prog;\n\tinteger pi;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);                    // cp0\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0); // cp1 sync\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0); // cp2\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h1); // cp3 r11\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h2); // cp4 r10\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h3); // cp5 r9\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0); // cp6 prime r11_vld\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0); // cp7 prime\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0); // cp8 prime\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h0); // cp9 prime\n\t\t// \u5355\u53d1 II=6\uff08=consumer\uff09\uff1a\u53cc\u62cd\u7a7a pop \u9501 rd_d1\uff1bFIFO\u22481 \u9760 warm-up\n\t\tfor (pi = 0; pi < BRANCH1_LEN; pi = pi + 1) begin\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h4); // issue\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h6); // bubble\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h6); // bubble\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h6); // bubble\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h6); // bubble\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h5); // advance\n\t\tend\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_ADDR, UPU1_CP_IDLE, 14'h6);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, UPU1_CP_IDLE, 14'h0);\n\tend\nendtask\n\ntask upu1_dp_prog;\n\tbegin\n\t\t// dp0\uff1a\u9884\u70ed r11_vld\uff08dpi_reg \u540e vld=0\uff0ctx \u4f1a\u88ab\u4e22\u6389\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t3,5,5,    // r11+=0\uff0c\u62c9\u9ad8 r11_vld\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h0000_0800, UDM_MB0_MRA_BASE + 32'h10); // dp1\uff1a\u9996\u5730\u5740 A0\uff08r9=0 \u65f6 issue \u4e0d\u524d\u8fdb\uff09\n\t\tdpi_reg(32'h0000_0400, __addr_stride[31:0]);       // dp2 r10=stride\n\t\tdpi_reg(32'h0000_0200, 32'h0);                     // dp3 r9=0\n\n\t\t// dp4: issue + arm\uff08\u62cd\u521d r9=0 \u2192 \u540c\u5740\u53d1\u51fa\u5e76\u88c5 stride\uff09\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,4,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t3,1,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\n\t\t// dp5: advance + \u6e05 r9\n\t\tdpi_opr(\n\t\t        // rsvd\n\t\t\t\t0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,0,0,0,\n\t\t\t\t0,5,5,\n\t\t\t\t3,0,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5,\n\t\t\t\t0,5,5\n\t\t);\n\t\tdpi_reg(32'h0000_0001, 32'h0); // dp6\uff1areg bubble\uff08\u5173 tx\uff09\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.4 dsw_prog\n//     \u529f\u80fd\uff1a\u8fde\u63a5 UPU1 \u5730\u5740 producer\u3001UDM \u8fd4\u56de\u4e0e UPU0 branch consumer\n//     \u8f93\u5165\uff1aupu1.tx0\u3001UDM.p0.mrd\u3001upu0.tx1\u3002\n//     \u8f93\u51fa\uff1aUDM.p0.mra\u3001upu0.rx1\u3001UDM.p1.mwd\uff1b\u8fd0\u884c\u671f\u4e0d\u5207\u6362\u8def\u7531\u3002\n//     \u5bf9\u9f50\uff1a\u5730\u5740\u8bf7\u6c42\u4e0e\u6700\u7ec8\u5199\u56de\u5747\u4e3a II=2\uff1bUDM \u8fd4\u56de\u5ef6\u8fdf\u7531 UPU0 fill \u5438\u6536\u3002\n// --------------------------------------------------------\n\n// branch1 dual-UPU path\n//    upu1.tx0(di3)   -->   udm.p0.mra(do26)\n//    upu0.rx1(do1)   <--   udm.p0.mrd(di20)\n//    upu0.tx1(di1)   -->   udm.p1.mwd(do28)\n// NOTE: WD_SDO0 \u5f53\u524d\u53ea\u6253\u5f00 do1 <- p0.mrd\uff1bdo0/rx0 \u672a\u63a5\u6536 p0.mrd\u3002\n\ninteger inst_num_dsw;\n\n\n// --------------------------------------------------------\n// medm sidecar (additive; hevy UPUs / existing routes untouched)\n//   UPU4: PRMT N_REP beats -> do1 (monitor dsw_di9 via SDO1|SDO6 additive)\n//   UPU5: park\n// --------------------------------------------------------\nlocalparam MEDM_N_REP = 16'd16;\ninteger inst_num_upu4;\ninteger inst_num_upu5;\n\nparameter OSEL_MEDM_LOAD01 = {`SFR_OSEL_DFT2GPR, `SFR_OSEL_DFT2GPR,\n                              `SFR_OSEL_MEM12GPR, `SFR_OSEL_MEM02GPR};\nparameter OSEL_MEDM_ALU_DO = {`SFR_OSEL_ALU12DO, `SFR_OSEL_ALU02DO,\n                              `SFR_OSEL_DFT2GPR,  `SFR_OSEL_DFT2GPR};\n\ntask upu4_prog;\n\tinteger r;\n\tinteger n4;\n\tinteger hold_pc;\n\tbegin\n\t\tn4 = 0;\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0); n4 = n4 + 1;\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, 32'h0102_0304); n4 = n4 + 1;\n\t\tupu_medm_reg(`WS_INST, `WD_MEM1, 32'h0); n4 = n4 + 1;\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL, OSEL_MEDM_LOAD01); n4 = n4 + 1;\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t             `WSEL_4, `WSEL_7, `WSEL_7, `WSEL_3, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\n\t\tupu_medm_reg(`WS_INST, `WD_MEM0, 32'h0000_0123); n4 = n4 + 1;\n\t\tupu_medm_reg(`WS_INST, `WD_OSEL, OSEL_MEDM_LOAD01); n4 = n4 + 1;\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_5, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\n\t\tfor (r = 0; r < MEDM_N_REP; r = r + 1) begin\n\t\t\tupu_medm_reg(`WS_INST, `WD_OSEL, OSEL_MEDM_ALU_DO); n4 = n4 + 1;\n\t\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t\t             `ALU_PRMT, `ALU2NOP,\n\t\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t             `RSEL_5, `RSEL_4, `RSEL_3, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\t\tn4 = n4 + 1;\n\t\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t\t             `ALU2NOP, `ALU2NOP,\n\t\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\t\tn4 = n4 + 1;\n\t\tend\n\n\t\thold_pc = n4;\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_NOTA, hold_pc[8:0],\n\t\t             `ALU2NOP, `ALU2NOP,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tn4 = n4 + 1;\n\t\tinst_num_upu4 = n4;\n\tend\nendtask\n\ntask upu5_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\t// keep a real medm ALU so scan counts upu5 as implemented\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS1, `BRH1_NOTA, 9'h0,\n\t\t             `ALU_UADD, `ALU2NOP,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_NOTA, 9'd2,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tinst_num_upu5 = 4;\n\tend\nendtask\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0000_0540);  // rx1 <- p0.mrd; 6b-packed do1=[11:6]=0x15(<<6); rx0 off\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h3000_0000);  // udm.p0.mra <- upu1.tx0\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0200);  // udm.p1.mwd <- upu0.tx1\n\n\t\t\t\tdsw_medm_reg(`WS_INST, `WD_SDO6, 32'h0000_A2C9); // medm upu4/5 additive\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_dsw = 5;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.5 uctl_prog\n//     \u529f\u80fd\uff1a\u7edf\u4e00\u542f\u52a8 UPU0\u3001UPU1\u3001DSW\uff0c\u5e76\u6309\u957f\u5ea6\u76f8\u5173\u7a97\u53e3\u81ea\u4e3b\u7ed3\u675f\u4eff\u771f\u3002\n//     \u8f93\u5165\uff1aUPU0/UPU1/DSW id\u3001UCTL_RUN_END\u3001BRANCH1_LEN\u3001UCTL_MULT_ALIGN\u3002\n//     \u8f93\u51fa\uff1astat_ext[0](start) \u5e7f\u64ad\u7ed9\u4e09\u4e2a\u7a0b\u5e8f\uff1b\u6392\u7a7a\u540e\u53d1\u51fa WS_SIMEND\u3002\n//     \u5bf9\u9f50\uff1a\u9ed8\u8ba4 LEN=16 \u65f6\u6700\u540e valid cycle=61\uff0cchecker e2e end=63\uff1b\u7a33\u6001 II=2\u3002\n// --------------------------------------------------------\n\ninteger inst_num_uctl;\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);   // p10_id=2(dsw)\n\t\tupu_medm_reg(`WS_INST, `WD_SDO7, 32'h0020_0800); // medm p4/p5\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00000802);   // p0/p1 = upu0/upu1\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00100505);   // set stat_ext[0] -> p0+p1+p10\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);  // clear stat_ext[0]\n\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_RUN_END, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\t// drain \u2192 then TB SIM_END\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_SIM_END, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tinst_num_uctl = 13;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.6 compile\n//     \u529f\u80fd\uff1a\u751f\u6210 UPU0\u3001UPU1\u3001DSW\u3001UCTL \u7684 IRAM \u521d\u59cb\u5316\u6587\u4ef6\n//     \u8f93\u5165\uff1aupu0_cp/dp\u3001upu1_cp/dp\u3001dsw\u3001uctl \u7a0b\u5e8f\n//     \u8f93\u51fa\uff1a*_IRAM_INITF\u3001MB \u521d\u59cb\u5316\u548c\u8bed\u4e49\u53c2\u8003 ref_out\uff1bref_out \u4e0d\u662f\u786c\u4ef6 golden\u3002\n// --------------------------------------------------------\n\n// integer cp_iram_hex, dp_iram_hex;  // declared in UASM_lib.v\n\ninitial begin\n\t$display(\"\\n>>> UASM_run start: compile case - l1_branch1_0_add_c2\\n\");\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"w\");\n\tupu0_cp_prog();\n\tupu0_dp_prog();\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\t$display(\"compiled upu0 prog.\\n\");\n\n\n\t// medm sidecar IRAM (additive)\n\tupu_medm_hex = $fopen(UPU4_CIRAM_INITF, \"w\");\n\tupu4_prog();\n\tfor (i = 0; i < ((1 << ICMAD_WIDTH) - inst_num_upu4); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu4 prog. n=%0d\", inst_num_upu4);\n\n\tupu_medm_hex = $fopen(UPU5_CIRAM_INITF, \"w\");\n\tupu5_prog();\n\tfor (i = 0; i < ((1 << ICMAD_WIDTH) - inst_num_upu5); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled upu5 prog. n=%0d\", inst_num_upu5);\n\n\t// dsw\n\tdsw_medm_hex = $fopen(DSW_IRAM_INITF, \"w\");\n\tdsw_prog();\n\tfor (i = 0; i < ((1 << 10) - inst_num_dsw); i = i + 1)\n\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t$fclose(dsw_medm_hex);\n\t$display(\"compiled dsw prog.\\n\");\n\n\t// uctl\n\tupu_medm_hex = $fopen(UCTL_IRAM_INITF, \"w\");\n\tuctl_prog();\n\tfor (i = 0; i < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\t$display(\"compiled uctl prog.\\n\");\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"a\");\n\tfor (i = UPU0_CP_USED; i < IRAM_MIN_ROWS; i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h6);\n\t$fclose(cp_iram_hex);\n\tcp_iram_hex = $fopen(UPU1_CIRAM_INITF, \"w\");\n\tupu1_cp_prog();\n\tfor (i = UPU1_CP_USED; i < IRAM_MIN_ROWS; i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, UPU1_CP_IDLE, 14'h0);\n\t$fclose(cp_iram_hex);\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"a\");\n\tfor (i = UPU0_DP_USED; i < IRAM_MIN_ROWS; i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(dp_iram_hex);\n\tdp_iram_hex = $fopen(UPU1_DIRAM_INITF, \"w\");\n\tupu1_dp_prog();\n\tfor (i = UPU1_DP_USED; i < IRAM_MIN_ROWS; i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%019h\", 76'h0);\n\t$fclose(dp_iram_hex);\n\n\tinit_mb();\n\t$display(\"compiled mb.\\n\");\n\n\t#10;\n\t$display(\">>> UASM_run end: l1_branch1_0_add_c2\\n\");\nend\n\n// ============================================================================\n// 3. di\n// ============================================================================\n\n// --------------------------------------------------------\n// 3.1 mb init\n// --------------------------------------------------------\n\ninteger udm_mbN_init_file, udm_file;\ninteger udm_idx;\ninteger w;\ninteger ref_out_file;\n\n`define INIT_DATA_BRANCH 1 // 0-random; 1-golden A[i]=__input_base+i @ __addr_start\n\ntask write_ref_out;\n\tinteger ri;\n\tbegin\n\t\tref_out_file = $fopen(\"./run/out/ref_out.hex\", \"w\");\n\t\tfor (ri = 0; ri < __in_len; ri = ri + 1) begin\n\t\t\t__ref_out[ri] = ref_branch(__test_in[__addr_start + ri]);\n\t\t\t$fdisplay(ref_out_file, \"%08h\", __ref_out[ri]);\n\t\tend\n\t\t$fclose(ref_out_file);\n\tend\nendtask\n\ntask init_mb;\n begin\n\t#1;\n\tfor (udm_file = 0; udm_file <= 11; udm_file = udm_file + 1) begin\n\t\tcase (udm_file)\n\t\t\t0:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb0_init.hex\",  \"w\");\n\t\t\t1:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb1_init.hex\",  \"w\");\n\t\t\t2:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb2_init.hex\",  \"w\");\n\t\t\t3:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb3_init.hex\",  \"w\");\n\t\t\t4:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb4_init.hex\",  \"w\");\n\t\t\t5:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb5_init.hex\",  \"w\");\n\t\t\t6:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb6_init.hex\",  \"w\");\n\t\t\t7:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb7_init.hex\",  \"w\");\n\t\t\t8:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb8_init.hex\",  \"w\");\n\t\t\t9:  udm_mbN_init_file = $fopen(\"./run/in/udm_mb9_init.hex\",  \"w\");\n\t\t\t10: udm_mbN_init_file = $fopen(\"./run/in/udm_mb10_init.hex\", \"w\");\n\t\t\t11: udm_mbN_init_file = $fopen(\"./run/in/udm_mb11_init.hex\", \"w\");\n\t\t\tdefault: udm_mbN_init_file = 0;\n\t\tendcase\n\n\t\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\t\tw = 32'h00000000;\n\t\t\tif (`INIT_DATA_BRANCH) begin\n\t\t\t\t// mb0[0..__addr_start+len): \u8fde\u7eed\u5e8f\u5217\uff0c__addr_start \u5904 = __input_base(250)\n\t\t\t\tif (udm_file == 0 &&\n\t\t\t\t    udm_idx < __addr_start + __in_len)\n\t\t\t\t\tw = __input_base + (udm_idx - __addr_start);\n\t\t\t\telse if (udm_file != 0)\n\t\t\t\t\tw = (udm_file << 16) + 32'h12345678 + udm_idx;\n\t\t\tend\n\t\t\telse\n\t\t\t\tw = $random;\n\n\t\t\tif (udm_file == 0)\n\t\t\t\t__test_in[udm_idx] = w;\n\n\t\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\t\tend\n\t\t$fclose(udm_mbN_init_file);\n\tend\n write_ref_out();\n end\nendtask\n\n// --------------------------------------------------------\n// 3.2 ports\n// --------------------------------------------------------\n\n// ============================================================================\n// 4. ref results\n//     write_ref_out() is called at end of init_mb()\n//     checker observable: run/out/dsw_di1.log \u4e2d vld=1 && rdy=1 \u7684 data\n//     ref_out meaning: \u6309\u8f93\u5165\u7d22\u5f15\u987a\u5e8f\u8bb0\u5f55\u52a0\u6cd5\u540e\u5206\u652f\u7ed3\u679c\uff0c\u957f\u5ea6\u4e3a BRANCH1_LEN\n// ============================================================================\n\n// C \u53c2\u8003\u7b97\u6cd5:\n//   len=__in_len; t=0x102; c=2; A[i]=__input_base+i @ __addr_start\n//   for (i = 0; i < len; i++) {\n//       uint32_t v = A[i] + c;\n//       if (v > t) v = 0x5555FFFF;\n//       A[i] = v;\n//   }\n\nfunction integer ref_branch;\n\tinput integer din;\n\tinteger v;\n\tbegin\n\t\tv = din + __scalar_c;\n\t\tif (v > __scalar_t)\n\t\t\tv = __scalar_sat;\n\t\tref_branch = v;\n\tend\nendfunction\n\n// ============================================================================\n// EoF\n// ============================================================================\n"
#!/usr/bin/env python3
"""
Standalone DSW checker for l1_branch1_0625_v1.

Generated by:
  check.py --gen

Run from any cwd:
  python dv/tc/l1/3_branch1/heavy_r0p2_v1/l1_branch1_chk.py
  python dv/tc/l1/3_branch1/heavy_r0p2_v1/l1_branch1_chk.py --dump
"""

# ---- case input parameters -------------------------------------------------
# This generated file is intended to run inside the case folder without importing
# any project-local code. Paths are relative to this file unless absolute.
CASE_NAME = 'l1_branch1_0'
REF_REL_PATH = '../../../run/out/ref_out.hex'
DSW_REL_PATHS = ['../../../run/out/dsw_di1.log']
UCTL_REL_PATH = '../../../run/out/uctl_inst.log'
MERGE = 'none'
ALIGN = "cycle"
REPORT_MD_NAME = "check_report.md"
DUMP_DIR_NAME = "dump"

# Human-readable metadata kept with the case. It is printed before the check.
DATA_SOURCE = 'upu0.tx1 -> DSW di1 -> UDM.p1.mwd'
DSW_PORT = 'di1 (single port, no merge)'
REF_FORMULA = 'ref_branch: v=A[i]+c; if(v>t) SAT'
DATA_CHAIN = 'UPU1(MRA) -> UDM/DSW -> UPU0(MRD+add+branch) -> tx1 -> di1'

PORT_MAPPING_TEXT = """═══════════════════════════════════════════════════════════════
PORT MAPPING
═══════════════════════════════════════════════════════════════
  Data source  : upu0.tx1 -> DSW di1 -> UDM.p1.mwd
  DSW port     : di1 (single port, no merge)
  Merge        : none
  Ref formula  : v=A[i]+c; if (v>t) v=SAT
  Expected len : derived from ref_out.hex
  Data chain   : UPU1(MRA) -> UDM/DSW -> UPU0(MRD+add+branch) -> tx1 -> di1

═══════════════════════════════════════════════════════════════"""

import argparse
import os
import re
import sys
from typing import List, Dict, Optional, Tuple


def _configure_text_output():
    """Prefer UTF-8 terminal output on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

# ── data structures ──────────────────────────────────────────────

class DswLine:
    """One line from dsw_doN.log or dsw_diN.log."""
    __slots__ = ('cyc', 'data', 'vld', 'rdy')

    def __init__(self, cyc: int, data: int, vld: int, rdy: int):
        self.cyc = cyc
        self.data = data
        self.vld = vld
        self.rdy = rdy

    def __repr__(self):
        return f"DswLine(cyc={self.cyc}, data=0x{self.data:08x}, vld={self.vld}, rdy={self.rdy})"


class Mismatch:
    """One mismatch between ref and actual."""
    __slots__ = ('idx', 'ref_val', 'actual_val', 'cyc')

    def __init__(self, idx: int, ref_val: int, actual_val: int, cyc: int = -1):
        self.idx = idx
        self.ref_val = ref_val
        self.actual_val = actual_val
        self.cyc = cyc

    def __repr__(self):
        return (f"Mismatch(idx={self.idx}, cyc={self.cyc}, "
                f"ref=0x{self.ref_val:08x}, res=0x{self.actual_val:08x})")


def _popcount(x: int) -> int:
    """Count number of 1-bits in an integer."""
    return bin(x & 0xFFFFFFFF).count('1')


class CheckResult:
    """Full comparison result with programmatic + AI-ready analysis."""
    __slots__ = ('case_name', 'ref_count', 'actual_count',
                 'match_count', 'mismatches', 'extra_actual', 'missing_ref',
                 'ports_checked', 'merge_mode',
                 'ref_values', 'actual_values', 'diagnostics')

    def __init__(self):
        self.case_name = ""
        self.ref_count = 0
        self.actual_count = 0
        self.match_count = 0
        self.mismatches: List[Mismatch] = []
        self.extra_actual: List[int] = []
        self.missing_ref: List[int] = []
        self.ports_checked: List[str] = []
        self.merge_mode = "none"
        self.ref_values: List[int] = []     # stored for head/tail display
        self.actual_values: List[int] = []  # stored for head/tail display
        self.diagnostics: List[Tuple[str, str]] = []

    @property
    def passed(self) -> bool:
        return (len(self.mismatches) == 0
                and len(self.extra_actual) == 0
                and len(self.missing_ref) == 0
                and self.ref_count == self.actual_count
                and self.ref_count > 0
                and not any(level == "ERROR" for level, _ in self.diagnostics))

    # ── bit-level analysis ──────────────────────────────────────

    def bit_error_distribution(self) -> Dict[str, int]:
        """Classify mismatches by number of bit errors."""
        dist = {'exact': self.match_count, '1-bit': 0, '2-4bit': 0,
                '5-8bit': 0, '9-16bit': 0, '17-32bit': 0}
        for m in self.mismatches:
            bits = _popcount(m.ref_val ^ m.actual_val)
            if bits == 1:
                dist['1-bit'] += 1
            elif bits <= 4:
                dist['2-4bit'] += 1
            elif bits <= 8:
                dist['5-8bit'] += 1
            elif bits <= 16:
                dist['9-16bit'] += 1
            else:
                dist['17-32bit'] += 1
        return dist

    def off_by_one_check(self) -> Optional[str]:
        """Detect if actual values are shifted relative to ref."""
        if not self.mismatches:
            return None
        # check: actual[i] == ref[i-1] for most mismatches
        if len(self.mismatches) >= 3 and self.actual_count > 0:
            off_by_prev = 0
            off_by_next = 0
            for m in self.mismatches:
                if m.idx < len(self.actual_values) and 0 <= m.idx - 1 < len(self.ref_values):
                    if self.actual_values[m.idx] == self.ref_values[m.idx - 1]:
                        off_by_prev += 1
                if m.idx < len(self.actual_values) and m.idx + 1 < len(self.ref_values):
                    if self.actual_values[m.idx] == self.ref_values[m.idx + 1]:
                        off_by_next += 1
            total = len(self.mismatches)
            if off_by_prev > total * 0.7:
                return f"off-by-1: res[i] ≈ ref[i-1] ({off_by_prev}/{total})"
            if off_by_next > total * 0.7:
                return f"off-by-1: res[i] ≈ ref[i+1] ({off_by_next}/{total})"
        return None

    def common_xor_patterns(self) -> List[Tuple[int, int]]:
        """Return top-3 XOR patterns (value, count)."""
        from collections import Counter
        xors = Counter()
        for m in self.mismatches:
            xors[m.ref_val ^ m.actual_val] += 1
        return xors.most_common(3)

    # ── display ─────────────────────────────────────────────────

    def report(self, fmt: str = 'text', max_mismatches: Optional[int] = 10) -> str:
        """
        Full report. fmt: 'text' for terminal, 'md' for markdown.
        """
        L = []  # lines
        sep = "═" if fmt == 'text' else "#"

        # ── header ──
        if fmt == 'text':
            L.append(f"{sep*48}")
            L.append(f"CHECK: {self.case_name or '(unnamed)'}")
            L.append(f"{sep*48}")
            L.append(f"source : {', '.join(self.ports_checked)}")
            if self.merge_mode not in ('none', 'res_out'):
                L.append(f"merge  : {self.merge_mode}")
            L.append("")
        else:
            L.append(f"# Check: {self.case_name or '(unnamed)'}")
            L.append("")
            L.append(f"| item | value |")
            L.append(f"|------|-------|")
            L.append(f"| data source | {', '.join(self.ports_checked)} |")
            L.append(f"| ref source | ref_out.hex |")
            L.append(f"| merge | {self.merge_mode} |")
            L.append("")

        # ── counts ──
        if fmt == 'text':
            L.append(f"── counts ──")
            L.append(f"  ref    : {self.ref_count}")
            L.append(f"  res    : {self.actual_count}")
            L.append(f"  match  : {self.match_count}")
            L.append(f"  mismatch: {len(self.mismatches)}")
            L.append(f"  extra  : {len(self.extra_actual)}")
            L.append(f"  missing: {len(self.missing_ref)}")
            pct = (self.match_count / max(self.ref_count, 1)) * 100
            L.append(f"  rate   : {pct:.1f}%")
        else:
            pct = (self.match_count / max(self.ref_count, 1)) * 100
            L.append(f"| ref count | {self.ref_count} |")
            L.append(f"| res count | {self.actual_count} |")
            L.append(f"| match | {self.match_count} |")
            L.append(f"| mismatch | {len(self.mismatches)} |")
            L.append(f"| extra | {len(self.extra_actual)} |")
            L.append(f"| missing | {len(self.missing_ref)} |")
            L.append(f"| match rate | {pct:.1f}% |")
        L.append("")

        # ── diagnostics ──
        if self.diagnostics:
            if fmt == 'text':
                L.append("── diagnostics ──")
                for level, msg in self.diagnostics:
                    L.append(f"  [{level}] {msg}")
            else:
                L.append("## diagnostics")
                L.append("| level | message |")
                L.append("|-------|---------|")
                for level, msg in self.diagnostics:
                    L.append(f"| {level} | {msg} |")
            L.append("")

        # ── head (first 5) ──
        if fmt == 'text':
            L.append(f"── head (first 5) ──")
            L.append(f"  {'idx':<4} {'ref':<12} {'res':<12} {'note'}")
        else:
            L.append(f"## head (first 5)")
            L.append(f"| idx | ref | res | note |")
            L.append(f"|-----|-----|--------|------|")
        n_head = min(5, max(self.ref_count, self.actual_count))
        for i in range(n_head):
            r = f"0x{self.ref_values[i]:08x}" if i < len(self.ref_values) else "(none)"
            a = f"0x{self.actual_values[i]:08x}" if i < len(self.actual_values) else "(none)"
            note = "✓" if i < len(self.ref_values) and i < len(self.actual_values) and self.ref_values[i] == self.actual_values[i] else "✗"
            if fmt == 'text':
                L.append(f"  {i:<4} {r:<12} {a:<12} {note}")
            else:
                L.append(f"| {i} | {r} | {a} | {note} |")
        L.append("")

        # ── tail (last 1) ──
        if self.ref_count > 1 or self.actual_count > 1:
            last_ref_idx = self.ref_count - 1
            last_act_idx = self.actual_count - 1
            r_last = f"0x{self.ref_values[last_ref_idx]:08x}" if self.ref_values else "(none)"
            a_last = f"0x{self.actual_values[last_act_idx]:08x}" if self.actual_values else "(none)"
            if fmt == 'text':
                L.append(f"── tail (last 1) ──")
                L.append(f"  ref[{last_ref_idx}]    = {r_last}")
                L.append(f"  res[{last_act_idx}]    = {a_last}")
            else:
                L.append(f"## tail (last 1)")
                L.append(f"| source | idx | value |")
                L.append(f"|--------|-----|-------|")
                L.append(f"| ref | {last_ref_idx} | {r_last} |")
                L.append(f"| res | {last_act_idx} | {a_last} |")
            L.append("")

        # ── mismatch detail (first 10) ──
        if self.mismatches:
            show_count = len(self.mismatches) if max_mismatches is None else max(0, max_mismatches)
            if fmt == 'text':
                L.append(f"── mismatches (first {show_count} of {len(self.mismatches)}) ──")
                L.append(f"  {'idx':<4} {'ref':<12} {'res':<12} {'xor':<12} {'bits'}")
            else:
                L.append(f"## mismatches (first {show_count} of {len(self.mismatches)})")
                L.append(f"| idx | ref | res | xor | bits |")
                L.append(f"|-----|-----|--------|-----|------|")
            for m in self.mismatches[:show_count]:
                xor_val = m.ref_val ^ m.actual_val
                bits = _popcount(xor_val)
                if fmt == 'text':
                    L.append(f"  {m.idx:<4} 0x{m.ref_val:08x} 0x{m.actual_val:08x} 0x{xor_val:08x} {bits}")
                else:
                    L.append(f"| {m.idx} | 0x{m.ref_val:08x} | 0x{m.actual_val:08x} | 0x{xor_val:08x} | {bits} |")
            if len(self.mismatches) > show_count:
                if fmt == 'text':
                    L.append(f"  ... ({len(self.mismatches) - show_count} more)")
                else:
                    L.append(f"")
                    L.append(f"*({len(self.mismatches) - show_count} more mismatches)*")
            L.append("")

        # ── bit-error distribution ──
        if self.mismatches:
            dist = self.bit_error_distribution()
            if fmt == 'text':
                L.append(f"── bit-error distribution ──")
                for label, count in dist.items():
                    if count > 0:
                        L.append(f"  {label:<12} {count}")
            else:
                L.append(f"## bit-error distribution")
                L.append(f"| class | count |")
                L.append(f"|-------|-------|")
                for label, count in dist.items():
                    if count > 0:
                        L.append(f"| {label} | {count} |")
            L.append("")

        # ── off-by-one detection ──
        shift = self.off_by_one_check()
        if shift:
            if fmt == 'text':
                L.append(f"── pattern ──")
                L.append(f"  {shift}")
            else:
                L.append(f"## pattern")
                L.append(f"  {shift}")
            L.append("")

        # ── common XOR patterns ──
        if len(self.mismatches) >= 3:
            top = self.common_xor_patterns()
            if top and top[0][1] > 1:
                if fmt == 'text':
                    L.append(f"── top XOR patterns (repeated diffs) ──")
                    for xor_val, cnt in top:
                        L.append(f"  0x{xor_val:08x} x {cnt}")
                else:
                    L.append(f"## top XOR patterns")
                    L.append(f"| xor value | count |")
                    L.append(f"|-----------|-------|")
                    for xor_val, cnt in top:
                        L.append(f"| 0x{xor_val:08x} | {cnt} |")
                L.append("")

        # ── AI analysis hints ──
        if len(self.mismatches) > 0:
            if fmt == 'text':
                L.append(f"── AI hints ──")
            else:
                L.append(f"## AI hints")
            hints = []
            if self.actual_count == 0:
                hints.append("res=0 → 写路径未通，检查 DSW SDO 路由 / UDM p1 使能")
            elif self.actual_count < self.ref_count:
                hints.append(f"res({self.actual_count}) < ref({self.ref_count}) → 输出截断，可能提前终止或 FIFO 不足")
            elif self.actual_count > self.ref_count:
                hints.append(f"res({self.actual_count}) > ref({self.ref_count}) → 多出 {self.actual_count - self.ref_count} 行，可能循环次数不对")
            if shift:
                hints.append(shift)
            if self.mismatches:
                dist = self.bit_error_distribution()
                if dist['1-bit'] > len(self.mismatches) * 0.5:
                    hints.append(f"多数是 1-bit 错误 → 可能单根信号线 stuck / 位选通错位")
            for h in hints:
                L.append(f"  • {h}" if fmt == 'text' else f"- {h}")
            L.append("")

        # ── result ──
        result_str = "PASS" if self.passed else "FAIL"
        if fmt == 'text':
            L.append(f"{sep*48}")
            L.append(f"RESULT: {result_str}")
            L.append(f"{sep*48}")
        else:
            L.append(f"---")
            L.append(f"**RESULT: {result_str}**")

        return "\n".join(L)

    def summary(self) -> str:
        """Short terminal summary (existing format, kept for quick use)."""
        return self.report(fmt='text')

    def detail(self, max_show: int = 20) -> str:
        """Short detail (for -v flag compatibility)."""
        return self.report(fmt='text', max_mismatches=max_show)


# ── parser ───────────────────────────────────────────────────────

def _hex_to_int(s: str) -> int:
    """Parse hex string, handling 'xxxxxxxx' as 0 (invalid data)."""
    s = s.strip()
    if s == 'xxxxxxxx' or s == 'xxxxxxx':
        return 0
    return int(s, 16)


def parse_dsw_log(path: str,
                  diagnostics: Optional[List[Tuple[str, str]]] = None,
                  strict: bool = False) -> List[DswLine]:
    """
    Parse a dsw_doN.log or dsw_diN.log file.

    Format:
      # cyc data vld rdy  or  # cyc vld data rdy
      0 00000000 0 1
      0 0 00000000 1
      ...
    """
    lines = []
    skipped = 0
    first_skip = ""
    with open(path, 'r', encoding='utf-8') as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw or raw.startswith('#'):
                continue
            parts = raw.split()
            if len(parts) < 4:
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: expected 4 columns, got {len(parts)}"
                continue
            try:
                cyc = int(parts[0])
                # cyc vld data rdy vs cyc data vld rdy
                if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
                    vld = int(parts[1])
                    data = _hex_to_int(parts[2])
                    rdy = int(parts[3])
                else:
                    data = _hex_to_int(parts[1])
                    vld = int(parts[2])
                    rdy = int(parts[3])
                lines.append(DswLine(cyc, data, vld, rdy))
            except (ValueError, IndexError):
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: parse failed: {raw}"
                continue
    if skipped:
        msg = f"{os.path.basename(path)} skipped {skipped} malformed line(s); first: {first_skip}"
        if strict:
            raise ValueError(msg)
        if diagnostics is not None:
            diagnostics.append(("WARN", msg))
    return lines


def parse_ref_hex(path: str,
                  diagnostics: Optional[List[Tuple[str, str]]] = None,
                  strict: bool = False) -> List[int]:
    """
    Parse ref_out.hex.

    Format: one 32-bit hex per line, empty last line allowed.
      56881234
      56891234
      ...
    """
    values = []
    skipped = 0
    first_skip = ""
    with open(path, 'r', encoding='utf-8') as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                values.append(int(raw, 16))
            except ValueError:
                skipped += 1
                if not first_skip:
                    first_skip = f"line {lineno}: parse failed: {raw}"
                continue
    if skipped:
        msg = f"{os.path.basename(path)} skipped {skipped} malformed ref line(s); first: {first_skip}"
        if strict:
            raise ValueError(msg)
        if diagnostics is not None:
            diagnostics.append(("WARN", msg))
    return values


# ── extract ──────────────────────────────────────────────────────

def get_vld_data(lines: List[DswLine]) -> List[Tuple[int, int]]:
    """
    Extract (cyc, data) for vld=1 entries only.
    Returns list of (cyc, data) in order of appearance.
    """
    return [(l.cyc, l.data) for l in lines if l.vld == 1]


def get_vld_stat(lines: List[DswLine]) -> Dict:
    """Return statistics about vld activity."""
    total = len(lines)
    vld1 = sum(1 for l in lines if l.vld == 1)
    vld0 = total - vld1
    cyc_first = -1
    cyc_last = -1
    for l in lines:
        if l.vld == 1:
            if cyc_first < 0:
                cyc_first = l.cyc
            cyc_last = l.cyc
    return {
        'total_lines': total,
        'vld1_count': vld1,
        'vld0_count': vld0,
        'first_vld_cyc': cyc_first,
        'last_vld_cyc': cyc_last,
    }


# ── merge ────────────────────────────────────────────────────────

def merge_port_data(port_data_list: List[List[Tuple[int, int]]],
                    mode: str = 'or',
                    align_by: str = 'cycle') -> List[Tuple[int, int]]:
    """
    Merge multiple port data streams into one.

    port_data_list: list of per-port [(cyc, data), ...] from get_vld_data().
    mode:
      'or'  — bitwise OR all ports' data at the same cyc
      'and' — bitwise AND
      'first' — take first port's data, ignore others

    align_by:
      'cycle' — require every port to have vld=1 on the same cycles
      'row'   — legacy row-index alignment; shortest sequence wins
    """
    if not port_data_list:
        return []
    if len(port_data_list) == 1:
        return port_data_list[0]
    if mode == 'first':
        return port_data_list[0]
    if mode not in ('or', 'and'):
        raise ValueError(f"unknown merge mode for multi-port data: {mode}")

    if align_by == 'cycle':
        cycle_lists = [[cyc for cyc, _ in pd] for pd in port_data_list]
        expected = cycle_lists[0]
        for idx, cycles in enumerate(cycle_lists[1:], 1):
            if cycles != expected:
                raise ValueError(
                    "multi-port vld cycles differ: "
                    f"port0 len={len(expected)} first={expected[:5]} "
                    f"port{idx} len={len(cycles)} first={cycles[:5]}"
                )
        min_len = len(expected)
    elif align_by == 'row':
        min_len = min(len(pd) for pd in port_data_list)
    else:
        raise ValueError(f"unknown align mode: {align_by}")

    merged = []
    for i in range(min_len):
        cyc = port_data_list[0][i][0]  # use first port's cyc
        if mode == 'or':
            val = 0
            for pd in port_data_list:
                val |= pd[i][1]
        elif mode == 'and':
            val = 0xFFFFFFFF
            for pd in port_data_list:
                val &= pd[i][1]
        merged.append((cyc, val))
    return merged


# ── compare ──────────────────────────────────────────────────────

def compare(ref_values: List[int],
            actual_pairs: List[Tuple[int, int]],
            case_name: str = "",
            ports: Optional[List[str]] = None,
            merge_mode: str = "none") -> CheckResult:
    """
    Compare reference values against actual (cyc, data) pairs.

    Args:
        ref_values: list of expected 32-bit values
        actual_pairs: list of (cyc, data) from DSW DO log (vld=1 only)
        case_name: label for reporting
        ports: port names for reporting
        merge_mode: 'or', 'and', 'first', or 'none'

    Returns:
        CheckResult with full pass/fail details
    """
    result = CheckResult()
    result.case_name = case_name
    result.ports_checked = ports or []
    result.merge_mode = merge_mode
    result.ref_count = len(ref_values)
    result.actual_count = len(actual_pairs)
    result.ref_values = ref_values
    result.actual_values = [v for _, v in actual_pairs]

    n = min(len(ref_values), len(actual_pairs))
    for i in range(n):
        ref = ref_values[i]
        cyc, actual = actual_pairs[i]
        if ref == actual:
            result.match_count += 1
        else:
            result.mismatches.append(Mismatch(i, ref, actual, cyc))

    # extra actual (beyond ref)
    if len(actual_pairs) > len(ref_values):
        result.extra_actual = [v for _, v in actual_pairs[len(ref_values):]]

    # missing ref (ref beyond actual)
    if len(ref_values) > len(actual_pairs):
        result.missing_ref = ref_values[len(actual_pairs):]

    return result


# ── main entry ───────────────────────────────────────────────────

def run_check(ref_path: Optional[str],
              dsw_paths: Optional[List[str]] = None,
              merge_mode: str = "or",
              case_name: str = "",
              vld_stat_only: bool = False,
              align_by: str = "cycle",
              strict_parse: bool = False) -> CheckResult:
    """
    Main entry point — callable from generated case check scripts.

    Actual data source: DSW DI/DO port logs (same format: cyc data vld rdy).
    vld=1 entries are extracted and compared against ref.

    Args:
        ref_path:    path to ref_out.hex (None for vld-stat-only mode)
        dsw_paths:   list of paths to dsw_diN.log or dsw_doN.log files
        merge_mode:  'or', 'and', 'first', 'none'
        case_name:   label for reporting
        vld_stat_only: if True, skip ref comparison, just show vld stats
        align_by:    'cycle' for strict multi-port cycle alignment, or 'row'
        strict_parse: if True, malformed input lines fail the check

    Returns:
        CheckResult
    """
    _configure_text_output()
    base = os.getcwd()
    dsw_paths = dsw_paths or []
    diagnostics: List[Tuple[str, str]] = []

    def _error_result(msg: str) -> CheckResult:
        result = CheckResult()
        result.case_name = case_name
        result.ports_checked = [os.path.basename(p).replace('.log', '') for p in dsw_paths]
        result.merge_mode = merge_mode if len(dsw_paths) > 1 else "none"
        result.diagnostics = diagnostics + [("ERROR", msg)]
        return result

    if vld_stat_only:
        for dp in dsw_paths:
            resolved = dp if os.path.isabs(dp) else os.path.join(base, dp)
            try:
                lines = parse_dsw_log(resolved, diagnostics=diagnostics, strict=strict_parse)
            except (OSError, ValueError) as exc:
                print(f"[ERROR] DSW log unreadable or malformed: {resolved}: {exc}")
                continue
            stat = get_vld_stat(lines)
            print(f"[{os.path.basename(dp)}]")
            print(f"  total={stat['total_lines']} vld=1:{stat['vld1_count']} "
                  f"vld=0:{stat['vld0_count']} "
                  f"first_vld_cyc={stat['first_vld_cyc']} "
                  f"last_vld_cyc={stat['last_vld_cyc']}")
        for level, msg in diagnostics:
            print(f"[{level}] {msg}")
        return CheckResult()

    # parse ref
    if ref_path is None:
        return _error_result("ref path required unless vld_stat_only=True")
    resolved_ref = ref_path if os.path.isabs(ref_path) else os.path.join(base, ref_path)
    try:
        ref_values = parse_ref_hex(resolved_ref, diagnostics=diagnostics, strict=strict_parse)
    except (OSError, ValueError) as exc:
        return _error_result(f"ref file unreadable or malformed: {resolved_ref}: {exc}")
    if not ref_values:
        return _error_result(f"ref file empty or unreadable: {resolved_ref}")

    # parse DSW port logs (DI or DO — same format)
    port_data = []
    port_names = []
    for dp in dsw_paths:
        resolved = dp if os.path.isabs(dp) else os.path.join(base, dp)
        try:
            lines = parse_dsw_log(resolved, diagnostics=diagnostics, strict=strict_parse)
        except (OSError, ValueError) as exc:
            return _error_result(f"DSW log unreadable or malformed: {resolved}: {exc}")
        vld_data = get_vld_data(lines)
        port_data.append(vld_data)
        port_names.append(os.path.basename(dp).replace('.log', ''))

    if not port_data or all(len(pd) == 0 for pd in port_data):
        return _error_result("no vld=1 data found in specified DSW ports")

    actual_mode = merge_mode if len(port_data) > 1 else "none"
    if len(port_data) > 1:
        try:
            actual_pairs = merge_port_data(port_data, merge_mode, align_by=align_by)
        except ValueError as exc:
            return _error_result(str(exc))
    else:
        actual_pairs = port_data[0]

    result = compare(ref_values, actual_pairs, case_name, port_names, actual_mode)
    result.diagnostics = diagnostics
    return result


def print_result(result: CheckResult, verbose: bool = False):
    """Print full report to stdout."""
    _configure_text_output()
    print(result.report(fmt='text', max_mismatches=None if verbose else 10))


def write_report_md(result: CheckResult, out_path: str) -> str:
    """Write markdown report to file."""
    content = result.report(fmt='md')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(content)
    return out_path


# ── dump ─────────────────────────────────────────────────────────

def load_uctl_first_inst_cyc(path: str) -> int:
    """Return the first UCTL instruction cycle after reset."""
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for raw in f:
            token = raw.strip()
            if not token or token.startswith('#'):
                continue
            return int(token.split()[0])
    raise ValueError(f"{path}: no uctl instruction line found")


def report_performance(dsw_path: str, uctl_path: str, input_num: int) -> None:
    """Print regression-compatible result-stream performance metrics."""
    lines = parse_dsw_log(dsw_path)
    cycles = [line.cyc for line in lines if line.vld == 1 and line.rdy == 1]
    start = load_uctl_first_inst_cyc(uctl_path)
    end = cycles[-1] + 2 if cycles else None

    print("=== PERFORMANCE (upu0 di1) ===")
    print(f"log            : {dsw_path} ({len(cycles)} vld=1 && rdy=1 beats)")
    print(f"input num      : {input_num} (__in_len)")
    if len(cycles) >= 2:
        gaps = [cycles[i + 1] - cycles[i] for i in range(len(cycles) - 1)]
        print(f"net throughput : {sum(gaps) / len(gaps):.4g} cyc/result")
    else:
        print("net throughput : N/A (need >=2 committed beats)")
    print(f"e2e start      : cyc={start} (uctl first inst after reset)")
    if end is None:
        print("e2e end        : N/A (no committed output)")
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        delay = end - start
        print(f"e2e end        : cyc={end} (last vld beat cyc={cycles[-1]} + 2 udm)")
        print(f"e2e delay      : {delay} cycles")
        print(
            f"e2e throughput : {delay / input_num:.4g} cyc/input "
            "(e2e_delay / input_num)"
        )
    print()


def dump_vld_hex(do_log_path: str, out_path: str) -> int:
    """
    Extract vld=1 data from a DSW DO log and write as clean hex file.

    Args:
        do_log_path: path to dsw_doN.log
        out_path:    where to write the clean hex file

    Returns:
        number of lines written
    """
    lines = parse_dsw_log(do_log_path)
    vld_data = get_vld_data(lines)
    with open(out_path, 'w', encoding='utf-8') as f:
        for _cyc, val in vld_data:
            f.write(f"{val:08x}\n")
    return len(vld_data)


def dump_vld_hex_multi(do_log_paths: List[str],
                       out_path: str,
                       merge_mode: str = 'or',
                       align_by: str = 'cycle') -> int:
    """
    Multi-port dump: merge vld=1 data from multiple DO logs, write clean hex.

    Args:
        do_log_paths: list of paths to dsw_doN.log
        out_path:     where to write the clean hex file
        merge_mode:   'or', 'and', 'first'
        align_by:     'cycle' or 'row' for multi-port merge

    Returns:
        number of lines written
    """
    port_data = []
    for dp in do_log_paths:
        lines = parse_dsw_log(dp)
        vld_data = get_vld_data(lines)
        port_data.append(vld_data)

    if len(port_data) > 1:
        merged = merge_port_data(port_data, merge_mode, align_by=align_by)
    else:
        merged = port_data[0] if port_data else []

    with open(out_path, 'w', encoding='utf-8') as f:
        for cyc, val in merged:
            f.write(f"{val:08x}\n")
    return len(merged)


# ── template generation ──────────────────────────────────────────

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_configure_text_output()

REF_PATH = os.path.join(_SCRIPT_DIR, REF_REL_PATH)
DSW_PATHS = [os.path.join(_SCRIPT_DIR, p) for p in DSW_REL_PATHS]
UCTL_PATH = os.path.join(_SCRIPT_DIR, UCTL_REL_PATH)
REPORT_MD = os.path.join(_SCRIPT_DIR, REPORT_MD_NAME)
DUMP_DIR = os.path.join(_SCRIPT_DIR, DUMP_DIR_NAME)


def print_port_mapping():
    print(PORT_MAPPING_TEXT)


# ---- main ------------------------------------------------------------------
# ---- medm sidecar check (additive; hevy path above unchanged) ----
MEDM_EXPECT_DI9 = [0x04030201] * 16
MEDM_DI9_REL = "../../../run/out/dsw_di9.log"


def _medm_load_vld(path):
    beats = []
    if not os.path.isfile(path):
        return beats
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4 or not parts[0].isdigit():
                continue
            if parts[1] in ("0", "1") and parts[2] not in ("0", "1"):
                vld, data_tok = parts[1], parts[2]
            else:
                data_tok, vld = parts[1], parts[2]
            if vld != "1" or "x" in data_tok.lower():
                continue
            beats.append(int(data_tok, 16) & 0xFFFFFFFF)
    return beats


def check_medm_sidecar(case_dir):
    """medm sidecar: parallel UPU4/5 -> di9; bitmatch + PERFORMANCE."""
    from pathlib import Path as _Path
    import sys as _sys
    log = os.path.normpath(os.path.join(case_dir, MEDM_DI9_REL))
    got = _medm_load_vld(log)
    exp = MEDM_EXPECT_DI9
    n = min(len(got), len(exp))
    match = sum(1 for i in range(n) if got[i] == exp[i])
    ok = len(got) >= len(exp) and match == len(exp)
    print("=== medm sidecar (dsw_di9 / PRMT) ===")
    print(f"expect n={len(exp)} got n={len(got)} match={match}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'} (medm)")
    try:
        root = None
        here = _Path(case_dir).resolve()
        for p in [here, *here.parents]:
            if (p / "run" / "scripts" / "checker_lib.py").is_file():
                root = p
                break
        if root is not None:
            _sys.path.insert(0, str(root / "run" / "scripts"))
            from checker_lib import report_medm_di9_performance
            report_medm_di9_performance(log, len(exp), base=root)
    except Exception as exc:
        print("=== PERFORMANCE (medm dsw_di9 / PRMT) ===")
        print(f"WARN: {exc}; skip medm performance")
    return ok



if __name__ == "__main__":
    # medm sidecar: run after hevy check path if imported helpers exist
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
    _v = _base / "app/l1/3_branch1_0/l1_branch1_0.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("l1_branch1_0", _v))
    # --- end stub gate ---
    import argparse
    ap = argparse.ArgumentParser(description=f"check l1_branch1_0")
    ap.add_argument('--dump', action='store_true',
                    help='dump vld=1 data to clean hex files')
    ap.add_argument('--no-report', action='store_true',
                    help='skip writing check_report.md')
    ap.add_argument('--align', choices=['cycle', 'row'], default=ALIGN,
                    help='multi-port alignment: cycle is strict, row is legacy')
    ap.add_argument('--strict-parse', action='store_true',
                    help='fail on malformed ref/log lines instead of warning')
    ap.add_argument('--no-info', action='store_true',
                    help='skip printing the PORT MAPPING block')
    ap.add_argument('--no-perf', action='store_true',
                    help='skip performance stats in the default bitmatch run')
    args = ap.parse_args()

    os.chdir(_SCRIPT_DIR)
    if not args.no_info:
        print_port_mapping()

    if args.dump:
        os.makedirs(DUMP_DIR, exist_ok=True)
        for dp in DSW_PATHS:
            if os.path.exists(dp):
                label = os.path.basename(dp).replace('.log', '')
                out = os.path.join(DUMP_DIR, f"{label}.hex")
                n = dump_vld_hex(dp, out)
                print(f"[DUMP] {label} -> {out} ({n} lines)")
    else:
        result = run_check(
            ref_path=REF_PATH,
            dsw_paths=DSW_PATHS,
            merge_mode=MERGE,
            case_name=CASE_NAME,
            align_by=args.align,
            strict_parse=args.strict_parse,
        )
        print_result(result, verbose=True)
        if not args.no_report:
            write_report_md(result, REPORT_MD)
            print(f"[REPORT] -> {REPORT_MD}")
        if not args.no_perf:
            try:
                report_performance(DSW_PATHS[0], UCTL_PATH, result.ref_count)
            except (OSError, ValueError) as exc:
                print("=== PERFORMANCE ===")
                print(f"WARN: {exc}; skip performance")
        _medm_ok = check_medm_sidecar(os.path.dirname(os.path.abspath(__file__)))
        sys.exit(0 if (result.passed and _medm_ok) else 1)

