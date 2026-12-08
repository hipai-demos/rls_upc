#!/usr/bin/env python3
"""ah31_block_scale: FLO(6)=2 then x<<28, exact dsw_di1."""

from __future__ import annotations

_ASM_TEXT = "// ============================================================================\n// File: ah31_block_scale.v\n//\n// Description:\n//     REAL on-chip block scale. int32 lanes, no 4-bit pack.\n//     Contract == ah31_block_scale.c selftest:\n//         x={1,6,3,2} -> scale=FLO(6)=2, y=x<<28\n//         di1 = {2, 0x10000000, 0x60000000, 0x30000000, 0x20000000}\n//     hevy grp1 HEVY_G1_FLO, then grp2 SHL. tx1 -> dsw_di1.\n//     Shift amount is the unrolled 30-scale of this vector (28).\n//     hevy PROC_1 ties grp1 in2 to 0, so this case does not issue PRMT.\n//\n// Revision:\n//     r1p0: 2026/10/31\n// ============================================================================\n\nlocalparam __in_len = 5;\n\nlocalparam UCTL_CEND    = 16'd400;\nlocalparam UCTL_SIM_END = 16'd400;\n\nlocalparam CP_IRAM_DEPTH = (1 << ICMAD_WIDTH);\nlocalparam DP_IRAM_DEPTH = (1 << IDMAD_WIDTH);\nlocalparam DP_DRAM_DEPTH = (1 << DTMAD_WIDTH);\n\ninteger dp_n;\ninteger inst_num_upu0cp;\ninteger inst_num_upu0dp;\ninteger inst_num_upu1cp;\ninteger inst_num_upu1dp;\ninteger inst_num_upu4;\ninteger inst_num_upu5;\ninteger inst_num_dsw;\ninteger inst_num_uctl;\ninteger dp_dram_hex;\n\n// Commit like ah06: park the group result into r28, copy to r0, add 0, tx1=r2.\ntask hv_commit;\n\tinput [2:0] park_sel;\n\tbegin\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,park_sel,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h0,3'h0);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h3,3'h5);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_reg(`LD_R1, 32'h0);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h1, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5);\n\t\tdp_n = dp_n + 1;\n\tend\nendtask\n\ntask hv_flo_tx;\n\tinput [31:0] a;\n\tbegin\n\t\tdpi_reg(`LD_R3, a);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_reg(`LD_R4, 32'h0);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        `HEVY_G1_FLO, 3'h5, 3'h5, 3'h0,3'h0,3'h0);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        `HEVY_G1_FLO, 3'h5, 3'h5, 3'h0,3'h0,3'h0);\n\t\tdp_n = dp_n + 1;\n\t\thv_commit(3'h5);\n\tend\nendtask\n\ntask hv_shl_tx;\n\tinput [31:0] val;\n\tinput [31:0] sh;\n\tbegin\n\t\tdpi_reg(`LD_R6, val);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_reg(`LD_R7, sh);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h0,3'h0, 3'h0,3'h5,3'h5);\n\t\tdp_n = dp_n + 1;\n\t\tdpi_opr(3'h0, 3'h0, 3'h0,3'h0,3'h0,3'h0, 3'h3,3'h3,3'h3,3'h3,\n\t\t        3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5, 3'h0,3'h5,3'h5,\n\t\t        3'h0,3'h0,3'h0, 3'h0,3'h5,3'h5);\n\t\tdp_n = dp_n + 1;\n\t\thv_commit(3'h6);\n\tend\nendtask\n\ntask upu0_dp_prog;\n\tbegin\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdp_n = 1;\n\t\thv_flo_tx(32'd6);\n\t\thv_shl_tx(32'd1, 32'd28);\n\t\thv_shl_tx(32'd6, 32'd28);\n\t\thv_shl_tx(32'd3, 32'd28);\n\t\thv_shl_tx(32'd2, 32'd28);\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tdp_n = dp_n + 1;\n\t\tinst_num_upu0dp = dp_n;\n\tend\nendtask\n\ntask upu0_cp_prog;\n\tinteger k;\n\treg [11:0] dp_last;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);\n\t\tfor (k = 1; k < inst_num_upu0dp - 1; k = k + 1)\n\t\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_PLS1, `M00_PLS1, 10'h0, k[11:0]);\n\t\tdp_last = inst_num_upu0dp - 1;\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, inst_num_upu0dp[9:0], dp_last);\n\t\tinst_num_upu0cp = inst_num_upu0dp + 1;\n\tend\nendtask\n\ntask upu1_cp_prog;\n\tbegin\n\t\tcpi_reg(`RADR_STAT1_MASK2, 16'h0100, 10'h000);\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_IDLT, `M00_PLS0, 10'h0, 14'h0);\n\t\tcpi_pcs(`PCS_NOX, `M10_BA, `M01_ADDR, `M00_PLS0, 10'h002, 14'h0);\n\t\tinst_num_upu1cp = 3;\n\tend\nendtask\n\ntask upu1_dp_prog;\n\tbegin\n\t\tdpi_opr(0,0, 0,0,0,0, 3,3,3,3, 0,5,5, 0,5,5, 0,5,5, 0,5,5, 0,5,5);\n\t\tinst_num_upu1dp = 1;\n\tend\nendtask\n\ntask upu4_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_NOTA, 9'd2,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tinst_num_upu4 = 3;\n\tend\nendtask\n\ntask upu5_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, `SFR_STMSK_EXT0_CNT0);\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_IDXX, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_NOTA, 9'd2,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7, `RSEL_7);\n\t\tinst_num_upu5 = 3;\n\tend\nendtask\n\ntask dsw_prog;\n\tbegin\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO0, 32'h0000_0015);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO1, 32'h0017_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO4, 32'h1000_0000);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_020c);\n\t\tdsw_medm_reg(`WS_INST, `WD_SDO6, 32'h0000_A2C9);\n\t\tdsw_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_PLS0, 9'h0,\n\t\t             `ALU_UADD, `ALU_BREV,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `WSEL_0, `WSEL_0, `WSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_dsw = 6;\n\tend\nendtask\n\ntask uctl_prog;\n\tbegin\n\t\tupu_medm_reg(`WS_INST, `WD_SDO9, 32'h00000800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO6, 32'h00000802);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO7, 32'h0020_0800);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h00100505);\n\t\tupu_medm_reg(`WS_INST, `WD_SDO5, 32'h0000_0000);\n\n\t\tupu_medm_reg(`WS_INST, `WD_STMSK, 32'h0000_0001);\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_CEND, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\n\t\tupu_medm_reg(`WS_INST, `WD_CNT0C, {UCTL_SIM_END, 16'h00});\n\t\tupu_medm_reg(`WS_INST, `WD_CNTMS, {16'h00, UctlCntMisc_cfg});\n\t\tupu_medm_opr(`CALL_N, `STAT_Y, `BRH0_PLS0, `BRH1_PLS1, 9'h0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tupu_medm_reg(`WS_SIMEND, `WD_ALUC, 32'h0);\n\n\t\tupu_medm_opr(`CALL_N, `STAT_N, `BRH0_PLS0, `BRH1_ADDR, 9'd0,\n\t\t             `ALU_DEFALT, `ALU_DEFALT,\n\t\t             `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7, `WSEL_7,\n\t\t             `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0, `RSEL_0);\n\t\tinst_num_uctl = 14;\n\tend\nendtask\n\ninitial begin\n\t$display(\"\\n>>> UASM_run start: compile case - ah31_block_scale\\n\");\n\t$display(\"  x={1,6,3,2} scale=2 y=<<28\");\n\n\tcp_iram_hex = $fopen(UPU0_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU0_DIRAM_INITF, \"w\");\n\tupu0_dp_prog();\n\tupu0_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu0cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h0);\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu0dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU0_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\t$display(\"compiled upu0 cp=%0d dp=%0d\", inst_num_upu0cp, inst_num_upu0dp);\n\n\tcp_iram_hex = $fopen(UPU1_CIRAM_INITF, \"w\");\n\tdp_iram_hex = $fopen(UPU1_DIRAM_INITF, \"w\");\n\tupu1_cp_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu1cp); i = i + 1)\n\t\tcpi_pcs(`PCS_NOX, `M10_BT, `M01_ADDR, `M00_PLS0, 10'h0, 14'h0);\n\tupu1_dp_prog();\n\tfor (i = 0; i < (DP_IRAM_DEPTH - inst_num_upu1dp); i = i + 1)\n\t\t$fdisplay(dp_iram_hex, \"%h\", 76'h0);\n\t$fclose(cp_iram_hex);\n\t$fclose(dp_iram_hex);\n\tdp_dram_hex = $fopen(UPU1_DDRAM_INITF, \"w\");\n\tfor (i = 0; i < DP_DRAM_DEPTH; i = i + 1)\n\t\t$fdisplay(dp_dram_hex, \"%08h\", 32'h0);\n\t$fclose(dp_dram_hex);\n\n\tupu_medm_hex = $fopen(UPU4_CIRAM_INITF, \"w\");\n\tupu4_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu4); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\n\tupu_medm_hex = $fopen(UPU5_CIRAM_INITF, \"w\");\n\tupu5_prog();\n\tfor (i = 0; i < (CP_IRAM_DEPTH - inst_num_upu5); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%016h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\n\tdsw_medm_hex = $fopen(DSW_IRAM_INITF, \"w\");\n\tdsw_prog();\n\tfor (i = 0; i < ((1 << 10) - inst_num_dsw); i = i + 1)\n\t\t$fdisplay(dsw_medm_hex, \"%016h\", 64'h0);\n\t$fclose(dsw_medm_hex);\n\n\tupu_medm_hex = $fopen(UCTL_IRAM_INITF, \"w\");\n\tuctl_prog();\n\tfor (i = 0; i < ((1 << UCTL_IADR_WIDTH) - inst_num_uctl); i = i + 1)\n\t\t$fdisplay(upu_medm_hex, \"%h\", 64'h0);\n\t$fclose(upu_medm_hex);\n\n\t$display(\"\\n>>> UASM_run end: ah31_block_scale\\n\");\nend\n"

import sys
from pathlib import Path

EXPECT = [2, 0x10000000, 0x60000000, 0x30000000, 0x20000000]


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "run" / "out").is_dir():
            return parent
    return here.parents[3]


def load_vld(path: Path) -> list[int]:
    beats: list[int] = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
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


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="ah31_block_scale check")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--no-perf", action="store_true")
    args = ap.parse_args()
    base = Path(args.root).resolve() if args.root else repo_root()
    sys.path.insert(0, str(base / "run" / "scripts"))
    from checker_lib import fail_stub, is_stub_asm_text, report_dsw_performance

    vpath = base / "app/aihot/ah31_block_scale/ah31_block_scale.v"
    if is_stub_asm_text(_ASM_TEXT):
        raise SystemExit(fail_stub("ah31_block_scale", vpath))

    log0 = base / "run" / "out" / "dsw_di1.log"
    got = load_vld(log0)
    print("ah31_block_scale")
    print("expect", [hex(x) for x in EXPECT])
    print("got   ", [hex(x) for x in got])
    ok = got == EXPECT
    print("RESULT:", "PASS" if ok else "FAIL")
    if not args.no_perf:
        report_dsw_performance(
            "dsw_di1 / expect",
            log0,
            input_num=len(EXPECT),
            base=base,
            max_beats=len(EXPECT),
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
