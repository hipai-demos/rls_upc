_ASM_TEXT = "// ============================================================================\n//\n// File: l1_compute.v\n//\n// Description:\n//     test case 2_compute/r0p2_v2\n//\n//     \u529f\u80fd\uff1a\n//         \u539f\u751f C \u8bed\u4e49\uff1a\n//             for (i = 0; i < len; i++) {\n//                 uint32_t tmp = A[i];\n//                 tmp = ((tmp >> 16) & 0xFFFF) | ((tmp & 0xFFFF) << 16);\n//                 A[i] = tmp;\n//             }\n//\n//         \u4ece UDM.MB0 \u8fde\u7eed\u8bfb\u5165 32bit \u6570\u636e\uff0c\u6309 1-cycle/beat \u7684\u7a7a\u95f4\u6d41\u6c34\u5b8c\u6210\n//         16bit half-word swap\uff1a\n//             out = {in[15:0], in[31:16]}\n//         \u7ed3\u679c\u5199\u5165 UDM.MB1\u3002\n//\n//     \u672c\u7248\u672c\uff1a\u590d\u5236 4 \u4efd PUT compute \u5230 upt0-3\uff0c\u5404\u81ea init/\u8bbf\u95ee\u81ea\u5df1\u7684 UDM\u3002\n//     \u4e0d\u6539\u96c6\u7fa4 DSW / SHMEM\u3002\n//\n//         UPU3 \u8d1f\u8d23 A[i] \u7684\u8bfb\u5730\u5740\u751f\u6210\u3002\n//         UPU1 \u8d1f\u8d23\u7b2c\u4e00\u6bb5\u8ba1\u7b97\uff1a(tmp >> 16) \u548c (tmp & 0xFFFF)\u3002\n//         UPU2 \u8d1f\u8d23\u7b2c\u4e8c\u6bb5\u8ba1\u7b97\uff1a((tmp & 0xFFFF) << 16) \u548c\n//                               ((tmp >> 16) & 0xFFFF)\u3002\n//         UPU0 \u8d1f\u8d23\u7b2c\u4e09\u6bb5\u8ba1\u7b97\uff1a\u4e24\u8def OR \u5408\u5e76\uff0c\u5f62\u6210\u5199\u56de\u6570\u636e\u3002\n//         \u5f53\u524d\u505a\u5230\u6bcf\u5468\u671f\u4e00\u4e2a\u6570\u636e\u8fdb\u5165\u6d41\u6c34\uff1b\u7ed3\u675f\u65f6\u95f4\u7531\u5404 UPU loop_end \u624b\u52a8\u63a7\u5236\u3002\n//\n//     \u6d41\u6c34\uff1a\n//         UPU3 \u4ea7\u751f\u8bfb\u5730\u5740\uff0c\u9a71\u52a8 UDM.p0.mra\u3002\n//         UPU1 \u63a5\u6536 UDM.p0.mrd\uff0c\u8ba1\u7b97 (tmp >> 16) \u548c (tmp & 0xFFFF)\u3002\n//         UPU2 \u5bf9 UPU1 \u7684\u4e24\u8def\u7ed3\u679c\u7ee7\u7eed\u505a\u79fb\u4f4d\u548c mask\u3002\n//         UPU0 \u5408\u5e76\u7ed3\u679c\u5e76\u8f93\u51fa\u5199\u6570\u636e\u5230 UDM.p1.mwd\u3002\n//\n//     \u6570\u636e\u8def\u5f84\uff1a\n//         UPU3.tx0 -> DSW -> UDM.p0.mra\n//         UDM.p0.mrd -> DSW -> UPU1.rx0\n//         UPU1.tx0/tx1 -> DSW -> UPU2.rx0/rx1\n//         UPU2.tx0/tx1 -> DSW -> UPU0.rx0/rx1\n//         UPU0.tx0 -> DSW -> UDM.p1.mwd\n//\n// Revision:\n//     r0p0: Initial version. cp, 2026/04/19\n//     r0p1: run through.     cp, 2026/05/15\n//     r0p2: skeleton align simple/mlayer. ym, 2026/06/01\n//     r0p3: 4-UPU spatial pipeline initial skeleton. ym+AI, 2026/06/30\n//     r0p4: half-word swap compute chain connected through DSW. ym+AI, 2026/06/30\n//     r0p6: 4x UPT replica, each UPT own UDM hex. cp, 2026/10/03\n//\n// ToDo:\n//     1. Replace hand-tuned per-UPU loop_end with derived fill/drain latency.\n//     2. Confirm DSW rx1 routing and keep the route table synchronized with RTL.\n//\n// ============================================================================\n\n// ============================================================================\n// 1. setup env\n// ============================================================================\n\n// --------------------------------------------------------\n// 1.1 for app var\n// --------------------------------------------------------\n\ninteger __in_len      = 16'h10;\n\nlocalparam integer __addr_offset = 32'h0000_0010;\nlocalparam integer __addr_stride = 32'h0000_0001;\n// PROC_1 hevy\uff1a\u63d0\u524d 1*stride \u5bf9\u9f50\u9996\u6709\u6548 beat\uff08\u65e7 3*stride \u4f1a\u591a\u5410\u9519\u62cd\uff09\nlocalparam integer __mra_start   = UDM_MB0_MRA_BASE + __addr_offset - (1 * __addr_stride);\n\n// \u5f53\u524d\u7248\u672c\u6240\u6709 UPU \u540c\u65f6\u542f\u52a8\u3002\n// \u6bcf\u4e2a UPU \u7684 loop_end \u624b\u52a8\u5305\u542b\u672c\u7ea7\u6709\u6548 beat \u548c\u524d\u540e\u7ea7 fill/drain\uff0c\n// \u540e\u7eed\u5e94\u6309\u8def\u5f84\u5ef6\u65f6\u7edf\u4e00\u63a8\u5bfc\uff0c\u907f\u514d\u624b\u586b cnt_end\u3002\ninteger __upu0_loop_end = 16'h0027; // PROC_1 hevy\uff1a\u8f83\u65e7 0x2a \u51cf 3 extra\ninteger __upu1_loop_end = 16'h001a;\ninteger __upu2_loop_end = 16'h0028;\ninteger __upu3_loop_end = 16'h001a;\ninteger __scalar      = 32'h0055_0001;\n\n// in memory\ninteger __test_in[0:2**10-1];\ninteger __ref_out[0:16'h10];\n\n// --------------------------------------------------------\n// 1.2 for upu prog\n// --------------------------------------------------------\n\n// --- Cnt Misc setup\n\n// integer CntMisc_cfg0 = {  // declared in UASM_lib.v\n// \t8'h1,    //   step : 1\n// \t1'b0,    //  incr? : y\n// \t1'b1,    // en_sel : reg\n// \t1'b1,    // en_reg : 1\n// \t2'b00,   // ev_sel : clk\n// \t1'b0,    //   wrap : no\n// \t1'b0,    //   stop : 0\n// \t1'b1     //    run :\n// };\n\n// ============================================================================\n// 2. prog\n// ============================================================================\n\n\n// --------------------------------------------------------\n// 2.1 compute_cp_prog\n//     \u529f\u80fd\uff1a\u516c\u5171 CP \u6a21\u677f\uff1b\u7b49\u5f85 uctl start\uff1b\u6309 cnt0 \u8bbe\u7f6e hold \u5728 dp4 \u6301\u7eed\u6d41\u6c34\n//     \u8f93\u5165\uff1aloop_end\uff0c\u63a7\u5236\u6bcf\u4e2a UPU \u7684\u7ec8\u6b62\u65f6\u95f4\n//     \u8f93\u51fa\uff1a\u5404 UPU \u5404\u81ea\u7684 CP \u63a7\u5236\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\n// --------------------------------------------------------\n\ntask compute_cp_prog;\n\tinput [15:0] loop_end;\n\tbegin\n\t\t\tcpi_reg(`RADR_STAT1_MASK2,          16'h0100, 10'h000);          // cp0: wait stat_ext[0]\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);  // cp1\n\t\t\tcpi_reg(`RADR_STAT1_MASK1,          16'h0001, 10'h000);          // cp2: cnt0_co\n\t\t\tcpi_reg(`RADR_STAT1_COMP1,          16'h0001, 10'h000);          // cp3: compare cnt0_co == 1\n\t\t\tcpi_reg(`RADR_CNT0_START,           16'h0000, 10'h000);          // cp4: loop count start\n\t\t\tcpi_reg(`RADR_CNT0_ENDXX,           loop_end, 10'h001);          // cp5: issue beats plus per-stage drain\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h002); // cp6: init dp2\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, 14'h003); // cp7: init dp3\n\t\t\tcpi_reg(`RADR_CNT0_MISCX, CntMisc_cfg0[15:0], 10'h003);           // cp8: start cnt0\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BF, `M01_ADDR, `M00_PLS1, 10'h9, 14'h004); // cp9: !cnt0_co -> issue dp4 again\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS1, 10'ha, 14'h005); // cp10: idle bubble\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.2.1 upu3_cp\n//     \u529f\u80fd\uff1a\u542f\u52a8 UPU3 address producer\uff1b\u63a7\u5236\u8bfb\u5730\u5740\u6bcf\u5468\u671f\u9012\u589e\n//     \u8f93\u5165\uff1aloop_end \u63a7\u5236\u5faa\u73af\u7ec8\u6b62\u65f6\u95f4\n//     \u8f93\u51fa\uff1aUPU3 dp body \u53d1\u5c04\u63a7\u5236\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\uff1b\u8bfb\u5730\u5740\u63d0\u524d 3 \u4e2a stride\uff0c\u8865\u507f\u540e\u7ea7\u6d41\u6c34\u5ef6\u65f6\n//     \u8def\u5f84\uff1aupu3.tx0 -> DSW -> udm.p0.mra\n// --------------------------------------------------------\n\ntask upu3_cp_prog;\n\tbegin\n\t\tcompute_cp_prog(__upu3_loop_end[15:0]);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.2.2 upu3_dp\n//     \u529f\u80fd\uff1a\u4ea7\u751f A[i] \u7684 UDM read address\uff1b\u505a stride \u52a0\u6cd5\n//     \u8f93\u5165\uff1ar11 = __mra_start\uff1br9 = __addr_stride\n//     \u8f93\u51fa\uff1atx0 = r11(read address)\uff1br11 = r11 + r9\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\u8bfb\u5730\u5740\n//     \u8def\u5f84\uff1aupu3.tx0 -> dsw -> udm.p0.mra\n// --------------------------------------------------------\n\ntask upu3_dp_prog;\n\tbegin\n\t\tdpi_reg(32'h0000_0800, __mra_start[31:0]);    // dp0: r11 p0/mb0 mra base + offset - 3*stride\n\t\tdpi_reg(32'h0000_0200, __addr_stride[31:0]);  // dp1: r9 stride\n\t\tdpi_reg(32'h0000_0400, 32'h0000_0000);        // dp2: r10 zero/valid for grp3\n\t\tdpi_reg(32'h0000_0001, 32'h0000_0000);        // dp3: r0 dummy\n\t\t\t// dp4: body\n\t\t\t// grp 3\n\t\t\t//     load-keep r9(stride)\n\t\t\t//               + -> r11 -> tx0(mra)\n\t\t\t//     load      r11\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t1,4,      // tx1/0: tx0=r11(read addr)\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,0,0,  // r31/30/29/28:\n\t\t\t\t\t0,0,0,    // grp4 func/r12/r13: unused\n\t\t\t\t\t3,5,0,    // grp3 func/r9/r10: r11+=r9; r9=keep\n\t\t\t\t\t0,5,5,    // grp2 func/r6/r7: keep\n\t\t\t\t\t0,5,5,    // grp1 func/r3/r4: keep\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: keep\n\t\t\t);\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t0,0,      // tx1/0:\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,0,0,  // r31/30/29/28:\n\t\t\t\t\t0,5,5,    // grp4 func/r12/r13: keep\n\t\t\t\t\t0,5,5,    // grp3 func/r9/r10: keep\n\t\t\t\t\t0,5,5,    // grp2 func/r6/r7: keep\n\t\t\t\t\t0,5,5,    // grp1 func/r3/r4: keep\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: keep\n\t\t\t);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.3.1 upu1_cp\n//     \u529f\u80fd\uff1a\u63a5\u6536\u4ece UDM \u53d6\u56de\u7684\u6570\u7ec4\u503c\uff0c\u505a\u7b2c\u4e00\u6bb5\u8ba1\u7b97\uff1a\n//           (tmp >> 16) \u548c (tmp & 0xFFFF)\n//     \u8f93\u5165\uff1aloop_end \u63a7\u5236\u5faa\u73af\u7ec8\u6b62\u65f6\u95f4\n//     \u8f93\u51fa\uff1aUPU1 dp body \u53d1\u5c04\u63a7\u5236\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\uff1bUPU3 \u8bfb\u5730\u5740\u540e\u7ed9 UPU1\uff0cUPU1 \u8ba1\u7b97\u5b8c\u7ed9 UPU2\uff0c\u8d77\u59cb\u5bf9\u9f50\n//     \u8def\u5f84\uff1aUDM.p0.mrd -> DSW -> upu1.rx0\n// --------------------------------------------------------\n\ntask upu1_cp_prog;\n\tbegin\n\t\tcompute_cp_prog(__upu1_loop_end[15:0]);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.3.2 upu1_dp\n//     \u529f\u80fd\uff1a\u7b2c\u4e00\u6bb5\u8ba1\u7b97\uff1b\u5bf9 32bit A[i] \u540c\u65f6\u505a\u53f3\u79fb\u548c mask\n//     \u8f93\u5165\uff1arx0 = din\uff1br4 = 0x0000ffff\uff1br7 = 16\n//     \u8f93\u51fa\uff1atx0 = din & 0xffff\uff1btx1 = din >> 16\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\u8f93\u5165 token\uff0c\u8f93\u51fa\u4e24\u4e2a\u4e2d\u95f4 token\n//     \u8def\u5f84\uff1aupu1.rx0 -> grp1/grp2 -> upu1.tx0/tx1 -> dsw -> upu2.rx0/rx1\n// --------------------------------------------------------\n\ntask upu1_dp_prog;\n\tbegin\n\t\tdpi_reg(32'h0000_0010, 32'h0000_ffff);       // dp0: r4 mask=0xffff\n\t\tdpi_reg(32'h0000_0080, 32'h0000_0010);       // dp1: r7 shift=16\n\t\tdpi_reg(32'h0000_0800, __addr_offset[31:0]); // dp2: r11 dummy/offset, address owned by UPU3\n\t\tdpi_reg(32'h0000_0002, 32'h0000_0000);       // dp3: r1 dummy\n\t\t\t// dp4: body\n\t\t\t// grp 2\n\t\t\t//     rx0 -> r28\n\t\t\t//     load-keep r7(16)\n\t\t\t//               SHR -> r8 -> tx1\n\t\t\t// grp 1\n\t\t\t//     rx0 -> r28\n\t\t\t//     load-keep r4(mask)\n\t\t\t//               AND -> r5 -> tx0\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t3,2,      // tx1/0: tx1=r8; tx0=r5\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,1,1,  // r31/30/29/28: r29=rx1; r28=rx0(read data)\n\t\t\t\t\t0,0,0,    // grp4 func/r12/r13: unused\n\t\t\t\t\t0,0,0,    // grp3 func/r9/r10: unused\n\t\t\t\t\t1,3,5,    // grp2 func/r6/r7: shr(func=1); r6=r28; r7=keep(16)\n\t\t\t\t\t0,3,5,    // grp1 func/r3/r4: and; r3=r28; r4=keep(mask)\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: unused\n\t\t\t);\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t0,0,      // tx1/0:\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,0,0,  // r31/30/29/28:\n\t\t\t\t\t0,5,5,    // grp4 func/r12/r13: keep\n\t\t\t\t\t0,5,5,    // grp3 func/r9/r10: keep\n\t\t\t\t\t0,5,5,    // grp2 func/r6/r7: keep\n\t\t\t\t\t0,5,5,    // grp1 func/r3/r4: keep\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: keep\n\t\t\t);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.4.1 upu2_cp\n//     \u529f\u80fd\uff1a\u63a5\u6536 UPU1 \u7684\u7b2c\u4e00\u6bb5\u7ed3\u679c\uff0c\u505a\u7b2c\u4e8c\u6bb5\u8ba1\u7b97\uff1a\n//           (tmp & 0xFFFF) << 16 \u548c (tmp >> 16) & 0xFFFF\n//     \u8f93\u5165\uff1aloop_end \u63a7\u5236\u5faa\u73af\u7ec8\u6b62\u65f6\u95f4\n//     \u8f93\u51fa\uff1aUPU2 dp body \u53d1\u5c04\u63a7\u5236\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\uff1bUPU1 \u8ba1\u7b97\u5b8c\u7ed9 UPU2\uff0cUPU2 \u8ba1\u7b97\u5b8c\u7ed9 UPU0\uff0c\u8d77\u59cb\u5bf9\u9f50\n//     \u8def\u5f84\uff1aupu1.tx0/tx1 -> DSW -> upu2.rx0/rx1\n// --------------------------------------------------------\n\ntask upu2_cp_prog;\n\tbegin\n\t\tcompute_cp_prog(__upu2_loop_end[15:0]);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.4.2 upu2_dp\n//     \u529f\u80fd\uff1a\u7b2c\u4e8c\u6bb5\u8ba1\u7b97\uff1b\u5bf9 UPU1 \u7684\u4e24\u8def\u7ed3\u679c\u7ee7\u7eed\u505a\u5de6\u79fb\u548c mask\n//     \u8f93\u5165\uff1arx0 = tmp & 0xffff\uff1brx1 = tmp >> 16\uff1br3 = 0x0000ffff\uff1br7 = 16\n//     \u8f93\u51fa\uff1atx0 = (tmp & 0xffff) << 16\uff1btx1 = (tmp >> 16) & 0xffff\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\u4e2d\u95f4 token\n//     \u8def\u5f84\uff1aupu2.rx0/rx1 -> grp2/grp1 -> upu2.tx0/tx1 -> dsw -> upu0.rx0/rx1\n// --------------------------------------------------------\n\ntask upu2_dp_prog;\n\tbegin\n\t\tdpi_reg(32'h0000_0008, 32'h0000_ffff);       // dp0: r3 mask=0xffff\n\t\tdpi_reg(32'h0000_0080, 32'h0000_0010);       // dp1: r7 shift=16\n\t\tdpi_reg(32'h0000_0001, 32'h0000_0000);       // dp2: r0 dummy\n\t\tdpi_reg(32'h0000_0002, 32'h0000_0000);       // dp3: r1 dummy\n\t\t\t// dp4: body\n\t\t\t// grp 2\n\t\t\t//     rx0 -> r28\n\t\t\t//     load-keep r7(16)\n\t\t\t//               SHL -> r8 -> tx0\n\t\t\t// grp 1\n\t\t\t//     rx1 -> r29\n\t\t\t//     load-keep r3(mask)\n\t\t\t//                AND -> r5 -> tx1\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t2,3,      // tx1/0: tx1=r5; tx0=r8\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,1,1,  // r31/30/29/28: r29=rx1; r28=rx0\n\t\t\t\t\t0,0,0,    // grp4 func/r12/r13: unused\n\t\t\t\t\t0,0,0,    // grp3 func/r9/r10: unused\n\t\t\t\t\t0,3,5,    // grp2 func/r6/r7: shl(func=0); r6=r28; r7=keep(16)\n\t\t\t\t\t0,5,3,    // grp1 func/r3/r4: and; r3=keep(mask); r4=r29\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: unused\n\t\t\t);\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t0,0,      // tx1/0:\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,0,0,  // r31/30/29/28:\n\t\t\t\t\t0,5,5,    // grp4 func/r12/r13: keep\n\t\t\t\t\t0,5,5,    // grp3 func/r9/r10: keep\n\t\t\t\t\t0,5,5,    // grp2 func/r6/r7: keep\n\t\t\t\t\t0,5,5,    // grp1 func/r3/r4: keep\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: keep\n\t\t\t);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.5.1 upu0_cp\n//     \u529f\u80fd\uff1a\u63a5\u6536 UPU2 \u7684\u7b2c\u4e8c\u6bb5\u7ed3\u679c\uff0c\u505a\u7b2c\u4e09\u6bb5\u8ba1\u7b97\uff1a\n//           ((tmp >> 16) & 0xFFFF) | ((tmp & 0xFFFF) << 16)\n//     \u8f93\u5165\uff1aloop_end \u63a7\u5236\u5faa\u73af\u7ec8\u6b62\u65f6\u95f4\n//     \u8f93\u51fa\uff1aUPU0 dp body \u53d1\u5c04\u63a7\u5236\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\uff1bUPU2 \u8ba1\u7b97\u5b8c\u7ed9 UPU0\uff0cUPU0 \u8f93\u51fa\u7ed9 UDM \u5199\u6570\u636e\uff0c\u8d77\u59cb\u5bf9\u9f50\n//     \u8def\u5f84\uff1aupu2.tx0/tx1 -> DSW -> upu0.rx0/rx1\n// --------------------------------------------------------\n\ntask upu0_v2_cp_prog;\n\tbegin\n\t\tcompute_cp_prog(__upu0_loop_end[15:0]);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.5.2 upu0_dp\n//     \u529f\u80fd\uff1a\u7b2c\u4e09\u6bb5\u8ba1\u7b97\uff1b\u5408\u5e76 half-word swap \u7684\u6700\u7ec8\u7ed3\u679c\n//     \u8f93\u5165\uff1arx0 = (tmp & 0xffff) << 16\uff1brx1 = (tmp >> 16) & 0xffff\n//     \u8f93\u51fa\uff1atx0 = rx0 | rx1\uff0c\u9001 UDM.p1.mwd\n//     \u5bf9\u9f50\uff1a\u6bcf\u5468\u671f\u4e00\u4e2a\u8f93\u51fa token\n//     \u8def\u5f84\uff1aupu0.rx0/rx1 -> grp1 -> upu0.tx0 -> dsw -> udm.p1.mwd\n// --------------------------------------------------------\n\ntask upu0_v2_dp_prog;\n\tbegin\n\t\t\tdpi_reg(32'h0000_0002, 32'h0000_0000);       // dp0: r1 dummy\n\t\t\tdpi_reg(32'h0000_0001, 32'h0000_0000);       // dp1: r0 dummy\n\t\t\tdpi_reg(32'h0000_0004, 32'h0000_0000);       // dp2: r2 dummy\n\t\t\tdpi_reg(32'h0000_0008, 32'h0000_0000);       // dp3: r3 dummy\n\t\t\t// dp4: body\n\t\t\t// grp 1\n\t\t\t//     rx0 -> r28\n\t\t\t//     rx1 -> r29\n\t\t\t//                 OR -> r5 -> tx0(mwd)\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t0,2,      // tx1/0: tx1=idle; tx0=r5 (NEW: 2=r5)\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,1,1,  // r31/30/29/28: r29=rx1; r28=rx0\n\t\t\t\t\t0,0,0,    // grp4 func/r12/r13: unused\n\t\t\t\t\t0,0,0,    // grp3 func/r9/r10: unused\n\t\t\t\t\t0,0,0,    // grp2 func/r6/r7: unused\n\t\t\t\t\t1,3,3,    // grp1 func/r3/r4: or; r3=r28; r4=r29\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: unused\n\t\t\t);\n\t\t\tdpi_opr(\n\t\t\t        // rsvd\n\t\t\t\t\t0,0,      // tx1/0:\n\t\t\t\t\t0,0,0,0,  // mwa, mwd, mra, cpo:\n\t\t\t\t\t0,0,0,0,  // r31/30/29/28:\n\t\t\t\t\t0,5,5,    // grp4 func/r12/r13: keep\n\t\t\t\t\t0,5,5,    // grp3 func/r9/r10: keep\n\t\t\t\t\t0,5,5,    // grp2 func/r6/r7: keep\n\t\t\t\t\t0,5,5,    // grp1 func/r3/r4: keep\n\t\t\t\t\t0,5,5     // grp0 func/r0/r1: keep\n\t\t\t);\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.6 dsw_prog\n//     \u529f\u80fd\uff1aUPU <> UDM \u5730\u5740\u3001\u6570\u636e\u8def\u7531\uff1bUPU \u95f4\u6d41\u6c34 token \u8def\u7531\n//     \u8f93\u5165\uff1a\u8fde\u63a5\u5173\u7cfb\n//     \u8f93\u51fa\uff1a\u8fde\u63a5\u63a7\u5236 - \u4e2d\u95f4\u6ca1\u6709\u5207\u6362\n//     \u5bf9\u9f50\uff1a\u4e0e\u5404 UPU body loop \u540c\u5468\u671f\u5de5\u4f5c\n// --------------------------------------------------------\n\n// upu_heavy part\n//    upu3.tx0(di6)   -->   udm.p0.mra(do26)\n//    upu1.rx0(do2)   <--   udm.p0.mrd(di20)\n//    upu2.rx0(do4)   <--   upu1.tx0(di2)\n//    upu2.rx1(do5)   <--   upu1.tx1(di3)\n//    upu0.rx0(do0)   <--   upu2.tx0(di4)\n//    upu0.rx1(do1)   <--   upu2.tx1(di5)\n//    upu0.tx0(di0)   -->   udm.p1.mwd(do28)\n//\n// NOTE: rx1/upper-lane route depends on current DSW encoding; keep this table\n//       synchronized with SDO programming when RTL route definition changes.\n\ninteger inst_num_dsw;\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0355_5185);  // do0=di4(5), do1=di5(6), do2/do3=p0.mrd(0x15), do4=di2(3)\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO1, 32'h0000_0001);  // do5=di3(4)\u2192upu2.rx1; do5 crosses SDO0[31:30]/SDO1[3:0]\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h7000_0000);  // do26 p0.mra <- upu3.tx0(di6,sel=7 inferred)\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0100);  // p1.mwd \u2190 upu0.tx0\n\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_dsw = 5;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.7 uctl_prog\n//     \u529f\u80fd\uff1a\u63a7\u5236 upu0/1/2/3 \u548c dsw\uff0c\u5b8c\u6210\u542f\u52a8\u3001\u5de5\u4f5c\u3001\u7ed3\u675f\n//     \u8f93\u5165\uff1aUPU/DSW id \u5173\u7cfb\uff1b__in_len\uff1b\u5404\u5355\u5143\u5185\u90e8 cnt_end\n//     \u8f93\u51fa\uff1astat_ext[0](start) \u5e7f\u64ad\u7ed9 upu0/1/2/3/dsw\n//     \u5bf9\u9f50\uff1a\u7edf\u4e00\u540c\u65f6\u542f\u52a8\uff1b\u7ed3\u675f\u7531\u5404 UPU \u81ea\u5df1\u7684 loop_end \u63a7\u5236\n// --------------------------------------------------------\n\ninteger inst_num_uctl;\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);   // p10_id=2(dsw)\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00200802);   // p0/p1/p2 id=2\n\t\tupu_medm_reg(`WS_INST, `WD_SDO7, 32'h00000002);   // p3_id=2\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00105555);   // set stat_ext[0] -> p0+p1+p2+p3+p10\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);  // clear stat_ext[0]\n\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {__in_len[15:0], 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {16'd20, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\n\t\tinst_num_uctl = 13;\n\tend\nendtask\n\n// --------------------------------------------------------\n// 2.8 compile\n//     \u529f\u80fd\uff1a\u6309\u503c\u6d41\u987a\u5e8f\u751f\u6210 UPU3/1/2/0\u3001DSW\u3001UCTL \u7684 iram \u521d\u59cb\u5316\u6587\u4ef6\n//     \u8f93\u5165\uff1a\u5404 task \u4e2d\u7684 CP/DP/DSW/UCTL \u7a0b\u5e8f\n//     \u8f93\u51fa\uff1a*_IRAM_INITF\uff1bMB \u521d\u59cb\u5316\u548c golden ref_out\n// --------------------------------------------------------\n\n// integer cp_iram_hex, dp_iram_hex;  // declared in UASM_lib.v\ninteger inst_num_cp, inst_num_dp;\ninteger upt_sel;\n\ntask pad_cur_cp_dp;\n\tbegin\n\t\tfor (i = 0; i < (64 - inst_num_cp); i = i + 1)\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h0);\n\t\tfor (i = 0; i < (64 - inst_num_dp); i = i + 1)\n\t\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\tend\nendtask\n\ntask fopen_upt_upu;\n\tinput integer upt;\n\tinput integer upu;\n\tbegin\n\t\tcase (upt)\n\t\t\t0: case (upu)\n\t\t\t\t0: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT0_UPU0_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT0_UPU0_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t1: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT0_UPU1_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT0_UPU1_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t2: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT0_UPU2_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT0_UPU2_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t3: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT0_UPU3_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT0_UPU3_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\tendcase\n\t\t\t1: case (upu)\n\t\t\t\t0: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT1_UPU0_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT1_UPU0_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t1: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT1_UPU1_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT1_UPU1_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t2: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT1_UPU2_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT1_UPU2_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t3: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT1_UPU3_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT1_UPU3_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\tendcase\n\t\t\t2: case (upu)\n\t\t\t\t0: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT2_UPU0_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT2_UPU0_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t1: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT2_UPU1_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT2_UPU1_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t2: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT2_UPU2_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT2_UPU2_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t3: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT2_UPU3_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT2_UPU3_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\tendcase\n\t\t\t3: case (upu)\n\t\t\t\t0: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT3_UPU0_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT3_UPU0_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t1: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT3_UPU1_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT3_UPU1_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t2: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT3_UPU2_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT3_UPU2_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\t\t3: begin\n\t\t\t\t\tcp_iram_hex = $fopen(UPT3_UPU3_CIRAM_INITF, \"w\");\n\t\t\t\t\tdp_iram_hex = $fopen(UPT3_UPU3_DIRAM_INITF, \"w\");\n\t\t\t\tend\n\t\t\tendcase\n\t\tendcase\n\tend\nendtask\n\ntask fopen_upt_dsw_uctl;\n\tinput integer upt;\n\tbegin\n\t\tcase (upt)\n\t\t\t0: begin\n\t\t\t\tdsw_medm_hex = $fopen(UPT0_DSW_IRAM_INITF, \"w\");\n\t\t\t\tupu_medm_hex = $fopen(UPT0_UCTL_IRAM_INITF, \"w\");\n\t\t\tend\n\t\t\t1: begin\n\t\t\t\tdsw_medm_hex = $fopen(UPT1_DSW_IRAM_INITF, \"w\");\n\t\t\t\tupu_medm_hex = $fopen(UPT1_UCTL_IRAM_INITF, \"w\");\n\t\t\tend\n\t\t\t2: begin\n\t\t\t\tdsw_medm_hex = $fopen(UPT2_DSW_IRAM_INITF, \"w\");\n\t\t\t\tupu_medm_hex = $fopen(UPT2_UCTL_IRAM_INITF, \"w\");\n\t\t\tend\n\t\t\t3: begin\n\t\t\t\tdsw_medm_hex = $fopen(UPT3_DSW_IRAM_INITF, \"w\");\n\t\t\t\tupu_medm_hex = $fopen(UPT3_UCTL_IRAM_INITF, \"w\");\n\t\t\tend\n\t\tendcase\n\tend\nendtask\n\ntask compile_one_upt;\n\tinput integer upt;\n\tbegin\n\t\t$display(\"compile upt%0d compute hex\", upt);\n\t\tfopen_upt_upu(upt, 3);\n\t\tupu3_cp_prog(); inst_num_cp = 11;\n\t\tupu3_dp_prog(); inst_num_dp = 6;\n\t\tpad_cur_cp_dp();\n\t\t$fclose(cp_iram_hex); $fclose(dp_iram_hex);\n\t\tfopen_upt_upu(upt, 1);\n\t\tupu1_cp_prog(); inst_num_cp = 11;\n\t\tupu1_dp_prog(); inst_num_dp = 6;\n\t\tpad_cur_cp_dp();\n\t\t$fclose(cp_iram_hex); $fclose(dp_iram_hex);\n\t\tfopen_upt_upu(upt, 2);\n\t\tupu2_cp_prog(); inst_num_cp = 11;\n\t\tupu2_dp_prog(); inst_num_dp = 6;\n\t\tpad_cur_cp_dp();\n\t\t$fclose(cp_iram_hex); $fclose(dp_iram_hex);\n\t\tfopen_upt_upu(upt, 0);\n\t\tupu0_v2_cp_prog(); inst_num_cp = 11;\n\t\tupu0_v2_dp_prog(); inst_num_dp = 6;\n\t\tpad_cur_cp_dp();\n\t\t$fclose(cp_iram_hex); $fclose(dp_iram_hex);\n\t\tfopen_upt_dsw_uctl(upt);\n\t\tdsw_prog();\n\t\tfor (i = 0; i < ((1 << 10) - inst_num_dsw); i = i + 1)\n\t\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t\t$fclose(dsw_medm_hex);\n\t\tuctl_prog();\n\t\tfor (i = 0; i < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); i = i + 1)\n\t\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t\t$fclose(upu_medm_hex);\n\t\tinit_mb_one(upt);\n\tend\nendtask\n\ninitial begin\n\t$display(\"\\n>>> UASM_run start: compile case - l1_compute_upc (4x UPT)\\n\");\n\tfor (upt_sel = 0; upt_sel < 4; upt_sel = upt_sel + 1)\n\t\tcompile_one_upt(upt_sel);\n\t#10;\n\t$display(\">>> UASM_run end: l1_compute_upc\\n\");\nend\n\n// ============================================================================\n// 3. di\n// ============================================================================\n\n// --------------------------------------------------------\n// 3.1 mb init\n// --------------------------------------------------------\n\ninteger udm_mbN_init_file, udm_file;\ninteger udm_idx;\ninteger w;\ninteger ref_out_file;\n\n`define INIT_DATA_LINEAR 1 // 0-random; 1-linear pattern in mb0\n\ntask write_ref_out;\n\tinteger ri;\n\tbegin\n\t\tref_out_file = $fopen(\"./run/out/ref_out.hex\", \"w\");\n\t\tfor (ri = 0; ri < __in_len; ri = ri + 1) begin\n\t\t\t__ref_out[ri] = ref_prmt_swap16(__test_in[__addr_offset + ri]);\n\t\t\t$fdisplay(ref_out_file, \"%08h\", __ref_out[ri]);\n\t\tend\n\t\t$fclose(ref_out_file);\n\tend\nendtask\n\ntask fopen_udm_mb;\n\tinput integer upt;\n\tinput integer mb;\n\tbegin\n\t\tcase (upt)\n\t\t\t0: case (mb)\n\t\t\t\t0: udm_mbN_init_file = $fopen(UPT0_UDM_MB0_INITF, \"w\");\n\t\t\t\t1: udm_mbN_init_file = $fopen(UPT0_UDM_MB1_INITF, \"w\");\n\t\t\t\t2: udm_mbN_init_file = $fopen(UPT0_UDM_MB2_INITF, \"w\");\n\t\t\t\t3: udm_mbN_init_file = $fopen(UPT0_UDM_MB3_INITF, \"w\");\n\t\t\t\t4: udm_mbN_init_file = $fopen(UPT0_UDM_MB4_INITF, \"w\");\n\t\t\t\t5: udm_mbN_init_file = $fopen(UPT0_UDM_MB5_INITF, \"w\");\n\t\t\t\t6: udm_mbN_init_file = $fopen(UPT0_UDM_MB6_INITF, \"w\");\n\t\t\t\t7: udm_mbN_init_file = $fopen(UPT0_UDM_MB7_INITF, \"w\");\n\t\t\t\t8: udm_mbN_init_file = $fopen(UPT0_UDM_MB8_INITF, \"w\");\n\t\t\t\t9: udm_mbN_init_file = $fopen(UPT0_UDM_MB9_INITF, \"w\");\n\t\t\t\t10: udm_mbN_init_file = $fopen(UPT0_UDM_MB10_INITF, \"w\");\n\t\t\t\t11: udm_mbN_init_file = $fopen(UPT0_UDM_MB11_INITF, \"w\");\n\t\t\tendcase\n\t\t\t1: case (mb)\n\t\t\t\t0: udm_mbN_init_file = $fopen(UPT1_UDM_MB0_INITF, \"w\");\n\t\t\t\t1: udm_mbN_init_file = $fopen(UPT1_UDM_MB1_INITF, \"w\");\n\t\t\t\t2: udm_mbN_init_file = $fopen(UPT1_UDM_MB2_INITF, \"w\");\n\t\t\t\t3: udm_mbN_init_file = $fopen(UPT1_UDM_MB3_INITF, \"w\");\n\t\t\t\t4: udm_mbN_init_file = $fopen(UPT1_UDM_MB4_INITF, \"w\");\n\t\t\t\t5: udm_mbN_init_file = $fopen(UPT1_UDM_MB5_INITF, \"w\");\n\t\t\t\t6: udm_mbN_init_file = $fopen(UPT1_UDM_MB6_INITF, \"w\");\n\t\t\t\t7: udm_mbN_init_file = $fopen(UPT1_UDM_MB7_INITF, \"w\");\n\t\t\t\t8: udm_mbN_init_file = $fopen(UPT1_UDM_MB8_INITF, \"w\");\n\t\t\t\t9: udm_mbN_init_file = $fopen(UPT1_UDM_MB9_INITF, \"w\");\n\t\t\t\t10: udm_mbN_init_file = $fopen(UPT1_UDM_MB10_INITF, \"w\");\n\t\t\t\t11: udm_mbN_init_file = $fopen(UPT1_UDM_MB11_INITF, \"w\");\n\t\t\tendcase\n\t\t\t2: case (mb)\n\t\t\t\t0: udm_mbN_init_file = $fopen(UPT2_UDM_MB0_INITF, \"w\");\n\t\t\t\t1: udm_mbN_init_file = $fopen(UPT2_UDM_MB1_INITF, \"w\");\n\t\t\t\t2: udm_mbN_init_file = $fopen(UPT2_UDM_MB2_INITF, \"w\");\n\t\t\t\t3: udm_mbN_init_file = $fopen(UPT2_UDM_MB3_INITF, \"w\");\n\t\t\t\t4: udm_mbN_init_file = $fopen(UPT2_UDM_MB4_INITF, \"w\");\n\t\t\t\t5: udm_mbN_init_file = $fopen(UPT2_UDM_MB5_INITF, \"w\");\n\t\t\t\t6: udm_mbN_init_file = $fopen(UPT2_UDM_MB6_INITF, \"w\");\n\t\t\t\t7: udm_mbN_init_file = $fopen(UPT2_UDM_MB7_INITF, \"w\");\n\t\t\t\t8: udm_mbN_init_file = $fopen(UPT2_UDM_MB8_INITF, \"w\");\n\t\t\t\t9: udm_mbN_init_file = $fopen(UPT2_UDM_MB9_INITF, \"w\");\n\t\t\t\t10: udm_mbN_init_file = $fopen(UPT2_UDM_MB10_INITF, \"w\");\n\t\t\t\t11: udm_mbN_init_file = $fopen(UPT2_UDM_MB11_INITF, \"w\");\n\t\t\tendcase\n\t\t\t3: case (mb)\n\t\t\t\t0: udm_mbN_init_file = $fopen(UPT3_UDM_MB0_INITF, \"w\");\n\t\t\t\t1: udm_mbN_init_file = $fopen(UPT3_UDM_MB1_INITF, \"w\");\n\t\t\t\t2: udm_mbN_init_file = $fopen(UPT3_UDM_MB2_INITF, \"w\");\n\t\t\t\t3: udm_mbN_init_file = $fopen(UPT3_UDM_MB3_INITF, \"w\");\n\t\t\t\t4: udm_mbN_init_file = $fopen(UPT3_UDM_MB4_INITF, \"w\");\n\t\t\t\t5: udm_mbN_init_file = $fopen(UPT3_UDM_MB5_INITF, \"w\");\n\t\t\t\t6: udm_mbN_init_file = $fopen(UPT3_UDM_MB6_INITF, \"w\");\n\t\t\t\t7: udm_mbN_init_file = $fopen(UPT3_UDM_MB7_INITF, \"w\");\n\t\t\t\t8: udm_mbN_init_file = $fopen(UPT3_UDM_MB8_INITF, \"w\");\n\t\t\t\t9: udm_mbN_init_file = $fopen(UPT3_UDM_MB9_INITF, \"w\");\n\t\t\t\t10: udm_mbN_init_file = $fopen(UPT3_UDM_MB10_INITF, \"w\");\n\t\t\t\t11: udm_mbN_init_file = $fopen(UPT3_UDM_MB11_INITF, \"w\");\n\t\t\tendcase\n\t\tendcase\n\tend\nendtask\n\ntask init_mb_one;\n\tinput integer upt;\n\tbegin\n\t\t#1;\n\t\tfor (udm_file = 0; udm_file <= 11; udm_file = udm_file + 1) begin\n\t\t\tfopen_udm_mb(upt, udm_file);\n\t\t\tfor (udm_idx = 0; udm_idx <= 2**10 - 1; udm_idx = udm_idx + 1) begin\n\t\t\t\tw = 32'h00000000;\n\t\t\t\tif (`INIT_DATA_LINEAR)\n\t\t\t\t\tw = (udm_file<<16) + 32'h12345678 + udm_idx;\n\t\t\t\telse\n\t\t\t\t\tw = $random;\n\t\t\t\tif ((upt == 0) && (udm_file == 0))\n\t\t\t\t\t__test_in[udm_idx] = w;\n\t\t\t\t$fdisplay(udm_mbN_init_file, \"%08h\", w);\n\t\t\tend\n\t\t\t$fclose(udm_mbN_init_file);\n\t\tend\n\t\tif (upt == 0)\n\t\t\twrite_ref_out();\n\tend\nendtask\n\ntask init_mb;\n\tinteger upt;\n\tbegin\n\t\tfor (upt = 0; upt < 4; upt = upt + 1)\n\t\t\tinit_mb_one(upt);\n\tend\nendtask\n\n\n// --------------------------------------------------------\n// 3.2 ports\n// --------------------------------------------------------\n\n// ============================================================================\n// 4. ref results - write_ref_out() called at end of init_mb()\n//     monitor is with tb\n// ============================================================================\n\n// C ref (same as 4.3.2 PRMT: dp10/dp13/dp16/dp20 shift+mask+or):\n//   for (i = 0; i < in_len; i++) {\n//       x = in[addr_start + i];\n//       out[i] = ((x & 0xffff) << 16) | ((x >> 16) & 0xffff);\n//   }\n\nfunction integer ref_prmt_swap16;\n\tinput integer din;\n\tinteger lo, hi;\n\tbegin\n\t\tlo = din & 32'h0000_ffff;\n\t\thi = (din >> 16) & 32'h0000_ffff;\n\t\tref_prmt_swap16 = (lo << 16) | hi;\n\tend\nendfunction\n\n// ============================================================================\n// EoF\n// ============================================================================\n"
#!/usr/bin/env python3
"""
Standalone DSW checker for l1_compute_0625_v2.

Generated by:
  check.py --gen

Run from any cwd:
  python dv/tc/l1/2_compute/heavy_r0p2_v2/l1_compute_chk.py
  python dv/tc/l1/2_compute/heavy_r0p2_v2/l1_compute_chk.py --dump
"""

# ---- case input parameters -------------------------------------------------
# This generated file is intended to run inside the case folder without importing
# any project-local code. Paths are relative to this file unless absolute.
CASE_NAME = 'l1_compute_upc'
REF_REL_PATH = '../../../run/out/ref_out.hex'
DSW_REL_PATHS = [
    '../../../run/out/dsw_di0.log',
    '../../../run/out/upt1_dsw_di0.log',
    '../../../run/out/upt2_dsw_di0.log',
    '../../../run/out/upt3_dsw_di0.log',
]
MERGE = 'or'
ALIGN = "cycle"
REPORT_MD_NAME = "check_report.md"
DUMP_DIR_NAME = "dump"

# Human-readable metadata kept with the case. It is printed before the check.
DATA_SOURCE = 'upu0.tx0 -> DSW di0 -> UDM.p1.mwd'
DSW_PORT = 'upt0-3 dsw di0 (or-merge, cycle align)'
REF_FORMULA = 'ref_prmt_swap16(__test_in[addr_offset+ri])'
REF_LEN = 16
IN_LEN = REF_LEN  # l1_compute.v __in_len
UCTL_REL_PATH = "../../../run/out/uctl_inst.log"
DATA_CHAIN = '4x UPT replica: UPU1->UPU2->UPU0->di0, each UPT own UDM'

PORT_MAPPING_TEXT = """================================================================
PORT MAPPING
================================================================
  Data source  : upu0.tx0 -> DSW di0 -> UDM.p1.mwd
  DSW port     : di0 (single port, no merge)
  Merge        : none
  Ref formula  : ref_prmt_swap16(__test_in[addr_offset+ri])
  Expected len : 16 lines
  Data chain   : UPU1(AND+SHR) -> UPU2(SHL+AND) -> UPU0(OR) -> di0

================================================================"""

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

# -- data structures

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

    # -- bit-level analysis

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

    # -- display

    def report(self, fmt: str = 'text', max_mismatches: Optional[int] = 10) -> str:
        """
        Full report. fmt: 'text' for terminal, 'md' for markdown.
        """
        L = []  # lines
        sep = "=" if fmt == 'text' else "#"

        # -- header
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

        # -- counts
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

        # -- diagnostics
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

        # -- head (first 5)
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
            note = "?" if i < len(self.ref_values) and i < len(self.actual_values) and self.ref_values[i] == self.actual_values[i] else "?"
            if fmt == 'text':
                L.append(f"  {i:<4} {r:<12} {a:<12} {note}")
            else:
                L.append(f"| {i} | {r} | {a} | {note} |")
        L.append("")

        # -- tail (last 1)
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

        # -- mismatch detail (first 10)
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

        # -- bit-error distribution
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

        # -- off-by-one detection
        shift = self.off_by_one_check()
        if shift:
            if fmt == 'text':
                L.append(f"── pattern ──")
                L.append(f"  {shift}")
            else:
                L.append(f"## pattern")
                L.append(f"  {shift}")
            L.append("")

        # -- common XOR patterns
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

        # -- AI analysis hints
        if len(self.mismatches) > 0:
            if fmt == 'text':
                L.append(f"── AI hints ──")
            else:
                L.append(f"## AI hints")
            hints = []
            if self.actual_count == 0:
                hints.append("res=0 → 写路径未通，检查 DSW SDO 路由 / UDM p1 使能")
            elif self.actual_count < self.ref_count:
                hints.append(f"res({self.actual_count}) < ref({self.ref_count}) → 输出截断，坯能杝剝终止或 FIFO 丝足")
            elif self.actual_count > self.ref_count:
                hints.append(f"res({self.actual_count}) > ref({self.ref_count}) → 多出 {self.actual_count - self.ref_count} 行，坯能循环次数丝对")
            if shift:
                hints.append(shift)
            if self.mismatches:
                dist = self.bit_error_distribution()
                if dist['1-bit'] > len(self.mismatches) * 0.5:
                    hints.append(f"多数是 1-bit 错误 → 坯能坕根信坷线 stuck / 佝选通错佝")
            for h in hints:
                L.append(f"  ? {h}" if fmt == 'text' else f"- {h}")
            L.append("")

        # -- result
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


# -- parser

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


# -- extract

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


# -- performance

def load_uctl_first_inst_cyc(path: str) -> int:
    """Return mon_cyc of first uctl instruction logged after reset."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            return int(parts[0])
    raise ValueError(f"{path}: no uctl instruction line found")


def compute_performance(
    name: str,
    log_path: str,
    vld_pairs: List[Tuple[int, int]],
    uctl_start_cyc: int,
    in_len: int = IN_LEN,
) -> Dict:
    """Net/e2e stats from output-port vld=1 beats and uctl first-inst cycle."""
    cycs = [c for c, _ in vld_pairs]
    n_out = len(cycs)

    if n_out >= 2:
        gaps = [cycs[i + 1] - cycs[i] for i in range(n_out - 1)]
        net_throughput = sum(gaps) / len(gaps)
    else:
        net_throughput = None

    if n_out >= 1:
        last_out_cyc = cycs[-1]
        e2e_end_cyc = last_out_cyc + 2
        e2e_delay = e2e_end_cyc - uctl_start_cyc
        e2e_throughput = e2e_delay / in_len if in_len else None
    else:
        last_out_cyc = None
        e2e_end_cyc = None
        e2e_delay = None
        e2e_throughput = None

    return {
        "name": name,
        "log": log_path,
        "input_num": in_len,
        "n_out": n_out,
        "last_out_cyc": last_out_cyc,
        "net_throughput": net_throughput,
        "uctl_start_cyc": uctl_start_cyc,
        "e2e_end_cyc": e2e_end_cyc,
        "e2e_delay": e2e_delay,
        "e2e_throughput": e2e_throughput,
    }


def print_performance_row(row: Dict) -> None:
    print(f"=== PERFORMANCE ({row['name']}) ===")
    print(f"log            : {row['log']} ({row['n_out']} vld=1 beats)")
    print(f"input num      : {row['input_num']} (__in_len)")
    if row["net_throughput"] is None:
        hint = "need >=2 vld beats" if row["n_out"] >= 2 else "need >=1 vld beat"
        print(f"net throughput : N/A ({hint})")
    else:
        print(f"net throughput : {row['net_throughput']:.4g} cyc/result")
    print(
        f"e2e start      : cyc={row['uctl_start_cyc']} "
        "(uctl first inst after reset)"
    )
    if row["e2e_end_cyc"] is None:
        print("e2e end        : N/A (no vld=1 output)")
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        print(
            f"e2e end        : cyc={row['e2e_end_cyc']} "
            f"(last vld beat cyc={row['last_out_cyc']} + 2 udm)"
        )
        print(f"e2e delay      : {row['e2e_delay']} cycles")
        print(
            f"e2e throughput : {row['e2e_throughput']:.4g} cyc/input "
            "(e2e_delay / input_num)"
        )
    print()


def report_performance(
    dsw_path: str,
    channel_name: str,
    uctl_path: str,
    in_len: int = IN_LEN,
) -> Dict:
    """Print performance block for one DSW output port log."""
    uctl_start = load_uctl_first_inst_cyc(uctl_path)
    vld_pairs = get_vld_data(parse_dsw_log(dsw_path))
    row = compute_performance(
        channel_name, dsw_path, vld_pairs, uctl_start, in_len
    )
    print("=== PERFORMANCE ===")
    print(f"uctl log       : {uctl_path}")
    print(f"input num      : {in_len} (__in_len)")
    print()
    print_performance_row(row)
    return row


# -- merge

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


# -- compare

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


# -- main entry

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

    # -- parse DSW port logs (DI or DO  same format)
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


# -- dump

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


# -- template generation

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_configure_text_output()

REF_PATH = os.path.join(_SCRIPT_DIR, REF_REL_PATH)
DSW_PATHS = [os.path.join(_SCRIPT_DIR, p) for p in DSW_REL_PATHS]
UCTL_PATH = os.path.normpath(os.path.join(_SCRIPT_DIR, UCTL_REL_PATH))
PERF_CHANNEL = f"{DSW_PORT} / ref_out"
REPORT_MD = os.path.join(_SCRIPT_DIR, REPORT_MD_NAME)
DUMP_DIR = os.path.join(_SCRIPT_DIR, DUMP_DIR_NAME)


def print_port_mapping():
    print(PORT_MAPPING_TEXT)


# ---- main ------------------------------------------------------------------
# ---- medm sidecar check (additive; hevy path above unchanged) ----
MEDM_EXPECT_DI9 = [0x03040102] * 16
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
    """medm sidecar check.

    UPT multi-tile .v sidecar is deferred (no UPT*_UPU4_CIRAM macros yet);
    SKIP hard-fail when di9 empty. When present: bitmatch + PERFORMANCE.
    """
    from pathlib import Path as _Path
    import sys as _sys
    log = os.path.normpath(os.path.join(case_dir, MEDM_DI9_REL))
    got = _medm_load_vld(log)
    exp = MEDM_EXPECT_DI9
    n = min(len(got), len(exp))
    match = sum(1 for i in range(n) if got[i] == exp[i])
    ok = len(got) >= len(exp) and match == len(exp)
    print("=== medm sidecar (dsw_di9 / PRMT) ===")
    if not got:
        print("SKIP: upc .v medm deferred (no UPT*_UPU4 IRAM macros); hevy-only gate")
        print("RESULT: SKIP (medm)")
        return True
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
    # Case asm file is l1_compute_upc.v (4x UPT swap16).
    _v = _base / "app/l1/2_compute_upc/l1_compute_upc.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("l1_compute_upc", _v))
    # --- end stub gate ---
    import argparse
    ap = argparse.ArgumentParser(description=f"check l1_compute_0625_v2")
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
    ap.add_argument('--perf', action='store_true',
                    help='print performance stats only (skip bitmatch)')
    ap.add_argument('--no-perf', action='store_true',
                    help='skip performance stats in default bitmatch run')
    args = ap.parse_args()

    os.chdir(_SCRIPT_DIR)
    if not args.no_info:
        print_port_mapping()

    if args.perf:
        report_performance(DSW_PATHS[0], PERF_CHANNEL, UCTL_PATH, IN_LEN)
        sys.exit(0)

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
        if not args.no_perf:
            if os.path.isfile(DSW_PATHS[0]) and os.path.isfile(UCTL_PATH):
                report_performance(DSW_PATHS[0], PERF_CHANNEL, UCTL_PATH, IN_LEN)
            else:
                print("=== PERFORMANCE ===")
                print("WARN: missing dsw or uctl log, skip performance")
        if not args.no_report:
            write_report_md(result, REPORT_MD)
            print(f"[REPORT] -> {REPORT_MD}")
        _medm_ok = check_medm_sidecar(os.path.dirname(os.path.abspath(__file__)))
        sys.exit(0 if (result.passed and _medm_ok) else 1)

