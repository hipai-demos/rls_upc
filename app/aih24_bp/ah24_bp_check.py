#!/usr/bin/env python3
"""ah24_bp参数化量化TPU运行与检查；模型源码根目录由参数或环境提供。

所有有效输出均参与 bitmatch；标准 C 单独给出误差，不以容差放宽 bitmatch。

修订 2026-11-05：M=N=8、K=16，独立核对两矩阵和完整dX/dW写回。
修订 2026-11-05：模型默认目录迁至 app/c_model，保留参数和环境变量覆盖。
修订 2026-11-02：接入 run_all.py，模型目录默认取环境配置或工作区 c_model。
修订 2026-11-02：后端和波形选择沿用 L1 的 -simulator、-defineHW 参数语义。
修订 2026-11-02：终端采用 L1 的 bitmatch、PERFORMANCE、SUMMARY 字段，供 regression 汇总。
修订 2026-11-03：按用户要求改为M=K=N=16，dX/dW各256项、共512项。
修订 2026-11-03：无参数读取公共流程的实际矩阵与输出；--run 保留独立输入。
修订 2026-11-03：检查真实 UDM 写回/读回，观察使用 DI；完整算子尚未运行。
修订 2026-11-03：按用户澄清删除额外核验回读，完成与计时端点为最终业务写口握手。
修订 2026-11-05：net 按完整乘积数归一化，与端到端统计统一使用 cyc/product。
修订 2026-11-12：新增参数化量化TPU、连续打包/还原与核内交叠；默认公共入口同步。
修订 2026-11-17：无参数公共流程将检查产物与动态库归档至 run/compiler-ai/aihot/ah24_bp/<时间戳>-public，避免写入仓库根目录。
"""
from __future__ import annotations
import prog_hex

import atexit
import argparse
from contextlib import redirect_stdout
import io
import ctypes as ct
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import shutil
import tempfile

def _scratch(name):
    base = Path(tempfile.mkdtemp(prefix="u2-"))
    atexit.register(shutil.rmtree, base, True)
    return base / str(name)

def _release_or_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in (here.parent, *here.parents):
        if (p / "run_all.py").is_file() and (p / "run").is_dir():
            return p
    return here.parents[2]

ROOT = _release_or_repo_root()
SOURCES = ["alu_int.c", "alu_rtl_fp.c", "alu_ieee.c", "alu_sfu.c"]
CASE = "ah24_bp"


def u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32(x: int) -> float:
    return struct.unpack("<f", struct.pack("<I", x))[0]


def write_hex(path: Path, data: list[int]) -> None:
    path.write_text("".join(f"{v:08x}\n" for v in data), encoding="utf-8")


def read_hex(path: Path) -> list[int]:
    return [int(x, 16) for x in path.read_text(encoding="utf-8").split()]


def command(argv: list[str], cwd: Path, log: Path) -> None:
    with log.open("w", encoding="utf-8") as out:
        out.write("cwd: "+str(cwd)+"\n")
        out.write("+ " + " ".join(map(str, argv)) + "\n")
        out.flush()
        result = subprocess.run(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                timeout=900)
    if result.returncode:
        raise RuntimeError(f"命令失败，见 {log}")


def beats(path: Path) -> list[tuple[int, int]]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 4:
            raise ValueError(f"无效输出行：{line}")
        cycle, valid, data, ready = parts
        if valid == "1":
            if ready != "1":
                raise ValueError("本用例验收需要连续就绪，出现反压")
            result.append((int(cycle), int(data, 16)))
    return result


def quant_configuration(m, k, n, fx, fw, fdy, overlap=True):
    """2026-11-12，Codex：参数化量化TPU合同；独立FP32 C数值接口保留。"""
    if min(m, k, n) < 4 or any(v % 4 for v in (m, k, n)):
        raise ValueError("M/K/N须为至少4的4倍数")
    if any(f < 0 or f > 20 for f in (fx, fw, fdy)):
        raise ValueError("fx/fw/fdy须在0..20")
    if max(m*k, k*n, m*n) > 1024 or max(m*k, k*n) > 512:
        raise ValueError("原始输入须各<=1024字，当前输出低半区须各<=512字")
    if (k*n + m*n)//4 > 512 or (m*n + m*k)//4 > 1024 or (m*k + k*n)//4 > 1024:
        raise ValueError("参数超出当前四bank分段容量")
    return dict(profile="quantized_tpu_bp_v1", M=m, K=k, N=n, fx=fx, fw=fw, fdy=fdy,
                overlap=bool(overlap), products=2*m*k*n, outputs=m*k+k*n,
                qx_base=m*n//4, qy_col_base=512+k*n//4, iw_base=m*k//4)


def quant_reference(model, work, p, tensors, *, existing_library=None, save=True):
    case_dir = Path(__file__).resolve().parent
    library = Path(existing_library) if existing_library is not None else work/"quant_reference.so"
    if existing_library is None:
        command(["/usr/bin/gcc", "-std=c11", "-O2", "-shared", "-fPIC", "-fno-fast-math",
             "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-DAIHOT_NO_MAIN",
             "-I", str(model/"include"), str(case_dir/"ah24_bp.c"), str(case_dir/"ah24_bp_cmodel.c"),
             *[str(model/"src"/s) for s in SOURCES], "-lm", "-o", str(library)], work, work/"reference-build.log")
    lib = ct.CDLL(str(library)); ptr = ct.POINTER(ct.c_uint32)
    source = [(ct.c_uint32*len(values))(*values) for values in tensors]
    m, k, n = (p[key] for key in ("M", "K", "N")); counts = (m*k, k*n)
    output = [(ct.c_uint32*c)() for c in counts]; integer = [(ct.c_uint32*c)() for c in counts]
    fn = lib.bp_quantized_cmodel; fn.argtypes = [ptr]*7+[ct.c_int]*6; fn.restype = ct.c_int
    status = fn(*source, *output, *integer, m, k, n, p["fx"], p["fw"], p["fdy"])
    if status:
        raise ValueError(f"量化cmodel拒绝输入：状态{status}（-1转换/参数越界，-2累加可能溢出）")
    standard = [(ct.c_uint32*c)() for c in counts]
    fn = lib.bp_fp32; fn.argtypes = [ct.POINTER(ct.c_float)]*5+[ct.c_int]*3; fn.restype = None
    fn(*[ct.cast(a, ct.POINTER(ct.c_float)) for a in [*source, *standard]], m, k, n)
    x, w, dy = [[f32(word) for word in values] for values in tensors]
    qx, qw, qy = [[round(math.ldexp(v, p[key])) for v in values]
                  for values, key in zip((x, w, dy), ("fx", "fw", "fdy"))]
    independent_integer = [
        [sum(qy[i*n+j]*qw[t*n+j] for j in range(n)) for i in range(m) for t in range(k)],
        [sum(qx[i*k+t]*qy[i*n+j] for i in range(m)) for t in range(k) for j in range(n)]]
    independent_float = [[u32(math.ldexp(v, -fraction)) for v in values]
                         for values, fraction in zip(independent_integer, (p["fdy"]+p["fw"], p["fx"]+p["fdy"]))]
    output, integer, standard = [[list(a) for a in groups] for groups in (output, integer, standard)]
    checks = {"integer_reference": all([v & 0xffffffff for v in a] == b
                                      for a, b in zip(independent_integer, integer)),
              "restore_reference": independent_float == output}
    quant_fn = lib.ah24_quantize; quant_fn.argtypes = [ptr, ptr, ct.c_int, ct.c_int]; quant_fn.restype = ct.c_int
    for label, src, want, fraction in zip(("X", "W", "dY"), source, (qx, qw, qy), (p["fx"], p["fw"], p["fdy"])):
        result = (ct.c_uint32*len(want))()
        checks["quantize_"+label] = quant_fn(src, result, len(want), fraction) == 0 and list(result) == [v & 0xffffffff for v in want]
    epsilon = 2**-24
    def bound(a, b, fa, fb, acc):
        ea, eb = 2**(-fa-1), 2**(-fb-1)
        quant = sum(abs(u)*eb+abs(v)*ea+ea*eb for u, v in zip(a, b))
        gamma = (2*len(a)*epsilon)/(1-2*len(a)*epsilon)
        return quant+gamma*sum(abs(u*v) for u, v in zip(a, b))+epsilon*abs(math.ldexp(acc, -fa-fb))+2**-149
    bounds = [[bound(dy[i*n:(i+1)*n], w[t*n:(t+1)*n], p["fdy"], p["fw"], independent_integer[0][i*k+t])
               for i in range(m) for t in range(k)],
              [bound(x[t::k], dy[j::n], p["fx"], p["fdy"], independent_integer[1][t*n+j])
               for t in range(k) for j in range(n)]]
    errors = [[abs(f32(a)-f32(b)) for a, b in zip(got, want)] for got, want in zip(output, standard)]
    checks["standard_error_bound"] = all(e <= b for es, bs in zip(errors, bounds) for e, b in zip(es, bs))
    if save:
        for name, values in (("cmodel", output), ("integer", integer), ("standard", standard)):
            write_hex(work/"run/out"/(name+".hex"), sum(values, []))
    return dict(output=output, integer=integer, standard=standard, bounds=bounds, errors=errors,
                checks=checks, quantized=[qx, qw, qy], max_abs_error=max(map(max, errors)), max_bound=max(map(max, bounds)))


def quant_main():
    parser = argparse.ArgumentParser(description="参数化BP：量化TPU cmodel与标准FP32 C误差界")
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--cmodel-only", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    for key, value in (("m", 8), ("k", 16), ("n", 8), ("fx", 10), ("fw", 10), ("fdy", 10)):
        parser.add_argument("--"+key, type=int, default=value)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--distribution", choices=("regular", "random"), default="regular")
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--c-model-root", type=Path, default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT/"app/c_model")
    parser.add_argument("-simulator", "--simulator", choices=("verilator",), default="verilator")
    parser.add_argument("-defineHW", action="append", default=[])
    args = parser.parse_args()
    if sys.platform != "linux" or Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        parser.error("请在Ubuntu-26.04使用/usr/bin/python3执行")
    p = quant_configuration(args.m, args.k, args.n, args.fx, args.fw, args.fdy, not args.serial)
    if not args.cmodel_only or args.run or args.root:
        parser.error("本入口仅支持--cmodel-only新建主机运行；新版TPU设备验收尚未接通")
    from zoneinfo import ZoneInfo
    stamp = dt.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    work = (args.run_dir or _scratch(stamp+"-host")).resolve()
    work.mkdir(parents=True, exist_ok=False); (work/"run/out").mkdir(parents=True)
    rng = random.Random(args.seed)
    tensors = [[u32((i % period - period//2)*0.125 if args.distribution == "regular" else rng.uniform(-1, 1))
                for i in range(count)] for count, period in zip((p["M"]*p["K"], p["K"]*p["N"], p["M"]*p["N"]), (17, 7, 11))]
    p.update(distribution=args.distribution, seed=args.seed)
    (work/"inputs.json").write_text(json.dumps(p, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for name, values in zip(("X", "W", "dY"), tensors):
        path = work/"run/in"/(name+".hex"); path.parent.mkdir(parents=True, exist_ok=True); write_hex(path, values)
    ref = quant_reference(args.c_model_root.resolve(), work, p, tensors); passed = all(ref["checks"].values())
    summary = (f"ah24_bp host M={p['M']} K={p['K']} N={p['N']}\nroot: {work}\nchecks: {ref['checks']}\n"
               f"max abs error vs FP32 C: {ref['max_abs_error']:.9g}\nmax theoretical bound: {ref['max_bound']:.9g}\n"
               f"RESULT        : {'PASS' if passed else 'FAIL'}\n")
    rows = [summary, "matrix\tindex\tcmodel\tstandard_C\tabs_error\ttheory_bound"]
    for label, a, b, errors, bounds in zip(("dX", "dW"), ref["output"], ref["standard"], ref["errors"], ref["bounds"]):
        rows += [f"{label}\t{i}\t{x:08x}\t{y:08x}\t{e:.12g}\t{limit:.12g}"
                 for i, (x, y, e, limit) in enumerate(zip(a, b, errors, bounds))]
    (work/"cmodel_check.txt").write_text("\n".join(rows)+"\n", encoding="utf-8")
    (work/"report.json").write_text(json.dumps(dict(configuration=p, mode="host", result="PASS" if passed else "FAIL",
        checks=ref["checks"], max_abs_error=ref["max_abs_error"], max_bound=ref["max_bound"]), indent=2)+"\n", encoding="utf-8")
    print(summary, end=""); return 0 if passed else 1


def device_inputs(p, distribution, seed):
    rng = random.Random(seed)
    sizes = (p["M"]*p["K"], p["K"]*p["N"], p["M"]*p["N"])
    return [[u32((i % period-period//2)*0.125 if distribution == "regular" else rng.uniform(-1, 1))
             for i in range(size)] for size, period in zip(sizes, (17, 7, 11))]


def prepare_device(work, p, tensors, plan, source):
    common = (ROOT/"hw/test/u2chip/u2chip_common.v").read_text(encoding="utf-8")
    for name in set(re.findall(r'"(\./run/in/[^\"]+)"', common)):
        path = work/name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_hex(path, [0]*1024)
    (work/"run/out").mkdir(parents=True, exist_ok=True)
    for bank in range(16):
        words = [0x7fc00001]*1024
        if bank < 3:
            words[:len(tensors[bank])] = tensors[bank]
        elif bank == 3:
            words[:8] = [p[key] for key in ("M", "K", "N", "fx", "fw", "fdy")]+[int(p["overlap"]), 0x42505431]
        prog_hex.put(work, "udm", words, upt=0, index=bank)
    (work/"program.v").write_text(source, encoding="utf-8")
    (work/"inputs.json").write_text(json.dumps(dict(configuration=p, tensors=tensors), indent=2)+"\n", encoding="utf-8")
    (work/"assemble.v").write_text("module UASM_run;\ninteger i;\n"+"".join(
        f'`include "{path.as_posix()}"\n' for path in (ROOT/"hw/test/u2chip/u2chip_configure.v",
        ROOT/"hw/test/u2chip/u2chip_common.v", ROOT/"sw/design/uasm/UASM_lib.v", work/"program.v"))+"endmodule\n", encoding="utf-8")


def execute_device(work):
    command(["/usr/bin/iverilog", "-g2012", "-I", str(ROOT), "-DAIHOT_EXTERNAL_INPUTS", "-o",
             str(work/"uasm.vvp"), str(work/"assemble.v")], work, work/"assemble-build.log")
    command(["/usr/bin/vvp", str(work/"uasm.vvp")], work, work/"assemble.log")
    model = next((p for p in (ROOT/"upc_rls_noVCD.vvp", ROOT/"hw"/"upc_rls_noVCD.vvp", ROOT/"upc_noVCD.vrl") if p.is_file()), ROOT/"upc_noVCD.vrl")
    with model.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise ValueError("需要 upc_rls_noVCD.vvp 或 upc_noVCD.vrl")
    (work/"model.json").write_text(json.dumps(dict(path=str(model), size=model.stat().st_size,
        mtime_ns=model.stat().st_mtime_ns, condition="continuous-ready"), indent=2)+"\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="codex_ah24_bp_", dir="/tmp") as directory:
        temporary = Path(directory)
        (temporary/"run").mkdir()
        (temporary/"run/in").symlink_to(work/"run/in", target_is_directory=True)
        out = temporary/"run/out"
        out.mkdir()
        try:
            command([str(model)], temporary, work/"simulation.log")
        finally:
            for path in out.glob("*.log"):
                if not path.name.startswith(("upt1_", "upt2_", "upt3_")):
                    shutil.copy2(path, work/"run/out"/path.name)


def check_device(work, plan, ref):
    """累计数流全量比较；每一笔实际MWA再与当拍MWD和最终数值配对。"""
    p = plan["configuration"]
    M, K, N = (p[key] for key in ("M", "K", "N"))
    qx, qw, qy = ref["quantized"]
    observed = {}
    def stream(di):
        if di not in observed:
            observed[di] = beats(work/f"run/out/dsw_di{di}.log")
        return observed[di]
    def values(rows):
        return [value for _, value in rows]
    checks = dict(ref["checks"])
    failures = []
    def compare(label, rows, wanted):
        actual = values(rows)
        checks[label] = actual == wanted
        if actual != wanted:
            first = next((i for i, (a, b) in enumerate(zip(actual, wanted)) if a != b), min(len(actual), len(wanted)))
            failures.append(dict(check=label, expected_count=len(wanted), actual_count=len(actual), index=first,
                actual=actual[first] if first < len(actual) else None, expected=wanted[first] if first < len(wanted) else None))
    expected_read, expected_input, quantized, row_addresses, col_addresses = [], [], [], [], []
    banks = [prog_hex.words(work, "udm", upt=0, index=i) for i in range(16)]
    tensors = [banks[i][:size] for i, size in enumerate((M*K, K*N, M*N))]
    checks["full_UDM_images"] = all(len(bank) == 1024 for bank in banks)
    row_writes, col_writes = [], []
    for stage, index in zip(plan["stages"], (1, 2, 0)):
        name, R, C, bank = (stage[key] for key in ("name", "rows", "width", "input_bank"))
        data = [v & 0xffffffff for v in ref["quantized"][index]]
        expected_read += [(1 << (10+bank))+i for i in range(R*C)]
        expected_input += tensors[index]
        quantized += data
        if name != "X":
            B, base = (1 << 14, 512) if name == "W" else (1 << 22, 0)
            address = [(B << (j%4)) | (base+(i//4)*C+(j//4)*4+i%4) for i in range(R) for j in range(C)]
            row_addresses += address
            row_writes.append((4 if name == "W" else 12, address, data))
        if name != "W":
            B, base = (1 << 14, p["qy_col_base"]) if name == "dY" else (1 << 22, p["qx_base"])
            address = [(B << (i%4)) | (base+(j//4)*R+(i//4)*4+j%4) for i in range(R) for j in range(C)]
            col_addresses += address
            col_writes.append((4 if name == "dY" else 12, address, data))
    qcount, rcount, ccount = len(quantized), len(row_addresses), len(col_addresses)
    low, high = [], []
    for integers, fraction in zip(ref["integer"], (p["fdy"]+p["fw"], p["fx"]+p["fdy"])):
        low += [u32(math.ldexp(v & 65535, -fraction)) for v in integers]
        high += [u32(math.ldexp((v if v < 0x80000000 else v-0x100000000) >> 16, 16-fraction)) for v in integers]
    final = ref["output"][0]+ref["output"][1]
    compare("original_read_addresses", stream(3), expected_read)
    compare("original_input_values", stream(20), expected_input)
    compare("quantized_and_low_halves", stream(2), quantized+low)
    compare("row_addresses_and_high_halves", stream(4), row_addresses+high)
    compare("column_addresses_and_FP32", stream(6), col_addresses+final)
    qcycles = [t for t, _ in stream(2)[:qcount]]
    wcount = K*N
    checks["quant_row_pairing"] = [t for t, _ in stream(4)[:rcount]] == qcycles[:K*N+M*N]
    checks["quant_col_pairing"] = [t for t, _ in stream(6)[:ccount]] == qcycles[wcount:]
    checks["restore_half_pairing"] = [t for t, _ in stream(2)[qcount:]] == [t for t, _ in stream(4)[rcount:]]
    cumulative, integer_final, integer_addresses, partial = {}, {}, {}, {}
    expected_a = []
    for lane in range(4):
        sums, wanted, addresses, raw_partial = [], [], [], []
        for ordinal, kernel in enumerate(plan["kernels"]):
            index=kernel.get("matrix_id",ordinal)
            R, C, P = (kernel[key] for key in ("R", "C", "P"))
            tile_first=kernel.get("tile_first",0)
            tiles=kernel.get("tile_count",R*C//16)
            addresses += [(0x04000000 | (1 << (18+lane)))+kernel["integer_base"]+i for i in range(tiles*4)]
            for tile in range(tile_first,tile_first+tiles):
                ct,rt=divmod(tile,R//4)
                col = ct*4+lane
                wanted += [ref["integer"][index][(rt*4+row)*C+col] for row in range(4)]
                for pt in range(P//4):
                    for sub in range(4):
                        row = rt*4+sub
                        def term(t):
                            return qy[row*N+t]*qw[col*N+t] if index == 0 else qx[t*K+row]*qy[t*N+col]
                        sums.append(sum(term(t) for t in range((pt+1)*4)) & 0xffffffff)
                        raw_partial.append(sum(term(t) for t in range(pt*4,(pt+1)*4)) & 0xffffffff)
        cumulative[lane], integer_final[lane], integer_addresses[lane], partial[lane] = sums, wanted, addresses, raw_partial
        data, wa = stream(8+2*lane), stream(9+2*lane)
        compare(f"all_cumulative_lane{lane}", data, sums)
        compare(f"TPU_partial_lane{lane}", stream(16+lane), raw_partial)
        compare(f"integer_addresses_lane{lane}", wa, addresses)
        data_at = dict(data)
        checks[f"integer_writes_lane{lane}"] = [data_at.get(t) for t, _ in wa] == wanted
    expected_integer_reads, final_addresses = [], []
    for kernel in plan["kernels"]:
        R, C, P = (kernel[key] for key in ("R", "C", "P"))
        tiles=range(kernel.get("tile_first",0),kernel.get("tile_first",0)+kernel.get("tile_count",R*C//16))
        expected_a += [0x0fc00000 | (kernel["a_base"]+((tile%(R//4))*(P//4)+pt)*4+row)
                       for tile in tiles for pt in range(P//4) for row in range(4)]
    for stage in plan["restores"]:
        R, C = (stage[key] for key in ("R", "C"))
        expected_integer_reads += [(1 << (18+j%4)) | (stage["integer_base"]+(j//4)*R+i)
                                   for i in range(R) for j in range(C)]
        final_addresses += [(1 << (10+stage["output_bank"]))+i for i in range(R*C)]
    if plan.get("restore_address_source") == 7:
        compare("matrix_A_read_addresses",stream(0),expected_a)
        compare("restore_read_addresses",stream(7),expected_integer_reads)
    else:
        compare("A_and_restore_read_addresses", stream(0), expected_a+expected_integer_reads)
    compare("actual_integer_memory", stream(28), ref["integer"][0]+ref["integer"][1])
    compare("final_FP32_write_addresses", stream(5), final_addresses)
    checks["final_source_pairing"] = [t for t, _ in stream(5)] == [t for t, _ in stream(6)[ccount:]]
    do48 = beats(work/"run/out/dsw_do48.log")
    do49 = beats(work/"run/out/dsw_do49.log")
    compare("UDM_p8_MWA", do48, integer_addresses[0]+final_addresses)
    compare("UDM_p8_MWD_all", do49, cumulative[0]+final)
    bus_data = dict(do49)
    checks["UDM_p8_all_write_transactions"] = [bus_data.get(t) for t, _ in do48] == integer_final[0]+final
    fp_transactions = [(t, address, bus_data.get(t)) for t, address in do48
                       if (address >> 26) & 3 == 0 and ((address >> 10) & 0xffff) in (16, 32)]
    checks["actual_final_bitmatch"] = [v for _, _, v in fp_transactions] == final
    errors = [abs(f32(v)-f32(s)) if v is not None and math.isfinite(f32(v)) else math.inf
              for (_, _, v), s in zip(fp_transactions, ref["standard"][0]+ref["standard"][1])]
    bounds = ref["bounds"][0]+ref["bounds"][1]
    checks["actual_FP32_C_error_bound"] = len(errors) == len(bounds) and all(e <= b for e, b in zip(errors, bounds))
    # 全部路由源及MWA均核对；没有MWA的累计MWD不是写事务，但已在上面全量bitmatch。
    checks.update(check_write_routes(work, row_writes, col_writes, integer_addresses, integer_final, final_addresses, final))
    tpu = stream(16)
    windows = [];cursor=0
    matrix_cycles={0:set(),1:set()}
    for ordinal,kernel in enumerate(plan["kernels"]):
        amount=kernel.get("input_words",kernel["R"]*kernel["C"]*kernel["P"]//16)
        group=tpu[cursor:cursor+amount];cursor+=amount
        matrix_cycles[kernel.get("matrix_id",ordinal)].update(t for t,_ in group)
        span = group[-1][0]-group[0][0]+1 if group else 0
        windows.append(dict(first=group[0][0] if group else None,last=group[-1][0] if group else None,
                            words=len(group),expected_words=amount,cycles=span,
                            mac_per_cycle=(amount*16/span) if span else None))
    checks["TPU_steady_16_MAC"] = all(w["words"] == w["expected_words"] and w["cycles"] == w["expected_words"] for w in windows)
    matrix_windows=[]
    for matrix in (0,1):
        times=matrix_cycles[matrix]
        span=max(times)-min(times)+1 if times else 0
        matrix_windows.append(dict(matrix="dX" if matrix==0 else "dW",active_cycles=len(times),
            full_window_cycles=span,full_window_mac_per_cycle=(M*K*N/span) if span else None))
    quant_windows=[];qcursor=0
    for stage in plan["stages"]:
        amount=stage["rows"]*stage["width"]
        request=stream(3)[qcursor:qcursor+amount]
        quant_windows.append(dict(name=stage["name"],count=len(request),
            cycles=request[-1][0]-request[0][0]+1 if request else None))
        qcursor+=amount
    if all(stage.get("packing")=="streaming" for stage in plan["stages"]):
        checks["quantization_input_II1"]=all(w["count"]==w["cycles"] for w in quant_windows)
    overlap_windows={}
    if plan.get("schedule")=="overlap":
        x_input=stream(20)[K*N+M*N:qcount]
        x_output=stream(2)[K*N+M*N:qcount]
        q_activity=set(range(x_input[0][0],x_output[-1][0]+1)) if x_input and x_output else set()
        dx_input=stream(28)[:M*K]
        dx_output=fp_transactions[:M*K]
        restore_activity=set()
        for (begin,_),(finish,_,_) in zip(dx_input,dx_output):
            restore_activity.update(range(begin,finish+1))
        overlap_windows=dict(dX_quantize_X_cycles=len(q_activity & matrix_cycles[0]),
                             dW_restore_dX_cycles=len(restore_activity & matrix_cycles[1]))
        checks["dX_overlaps_quantize_X"]=overlap_windows["dX_quantize_X_cycles"]>0
        checks["dW_overlaps_restore_dX"]=overlap_windows["dW_restore_dX_cycles"]>0
        int_writes={t for t,a in do48 if (a>>26)&3==1}
        checks["integer_read_write_time_separation"]=not ({t for t,_ in stream(7)} & int_writes)
    last = fp_transactions[-1][0] if fp_transactions else None
    first = fp_transactions[0][0] if fp_transactions else None
    control=[line.split() for line in (work/"run/out/uctl_inst.log").read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    begin=int(control[0][0]) if control else None
    delay=last-begin if last is not None and begin is not None else None
    count = len(final)
    mean = (last-first)/(count-1) if first is not None and last is not None and count > 1 else None
    result = dict(result="PASS" if all(checks.values()) else "FAIL",mode="device",schedule=plan.get("schedule","serial"),
        configuration=p,checks=checks,failures=failures,expected=count,actual=len(fp_transactions),
        bit_match=sum(v == e for (_, _, v), e in zip(fp_transactions, final)),
        extra_beats=max(0,len(fp_transactions)-count),missing_beats=max(0,count-len(fp_transactions)),
        e2e_start_cycle=begin,e2e_end_cycle=last,e2e_delay=delay,e2e_throughput=delay/p["products"] if delay is not None else None,
        net_throughput=mean*count/p["products"] if mean is not None else None,
        max_abs_error=max(errors,default=0) if all(math.isfinite(e) for e in errors) else None,
        TPU_windows=windows,TPU_matrix_windows=matrix_windows,quantization_windows=quant_windows,
        overlap_windows=overlap_windows,image_words=plan["image_words"],
        observation="原生DSW DI与DO48/49写请求日志；物理SRAM写沿未导出",run=str(work))
    return result, fp_transactions


def check_write_routes(work, row_writes, col_writes, addresses, integer_final, fp_addresses, fp_values):
    """按实际执行的DSW配置重建每个MWA，覆盖未使用写口和原始输入保护。"""
    all_di, ready = {}, {}
    for di in range(38):
        all_di[di], ready[di] = {}, {}
        for line in (work/f"run/out/dsw_di{di}.log").read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"): continue
            cycle, valid, word, sink_ready = line.split()
            if valid == "1":
                cycle = int(cycle)
                all_di[di][cycle] = None if any(x in word.lower() for x in "xz") else int(word,16)
                ready[di][cycle] = sink_ready == "1"
    image = prog_hex.words(work, "dsw", upt=0)
    route = 0
    actual = {port:[] for port in range(16)}
    valid_image = True
    writes_ready = True
    for line in (work/"run/out/dsw_inst.log").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cycle, pc, encoded = line.split()
        cycle, pc, word = int(cycle), int(pc), int(encoded,16)
        valid_image &= pc < len(image) and image[pc] == word
        dst, src = (word >> 32) & 31, (word >> 37) & 31
        if not word >> 63 and 16 <= dst <= 29 and src == 0:
            shift = (dst-16)*32
            route = (route & ~(0xffffffff << shift)) | ((word & 0xffffffff) << shift)
        for port in range(16):
            a = ((route >> (6*(24+3*port))) & 63)-1
            d = ((route >> (6*(25+3*port))) & 63)-1
            if a >= 0 and cycle in all_di.get(a,{}):
                actual[port].append((all_di[a][cycle],all_di.get(d,{}).get(cycle)))
                writes_ready &= ready[a].get(cycle,False) and ready.get(d,{}).get(cycle,False)
    expected = {port:[] for port in range(16)}
    for port, wa, wd in row_writes+col_writes:
        expected[port] += list(zip(wa,wd))
    # row/column列表分别保存；p4的W在dY之前，p12的dY在X之前，均与执行顺序一致。
    for lane in range(4):
        expected[8+lane] = list(zip(addresses[lane],integer_final[lane]))
    expected[8] += list(zip(fp_addresses,fp_values))
    return dict(DSW_executed_image=valid_image,
                routed_writes_ready=writes_ready,
                all_UDM_write_routes=all(actual[p] == expected[p] for p in range(16)),
                original_banks_readonly=all(address is not None and not any((address >> (10+b)) & 1 for b in range(3))
                                          for pairs in actual.values() for address,_ in pairs),
                initial_output_sentinels=all(v == 0x7fc00001 for b in (4,5)
                                     for v in prog_hex.words(work, "udm", upt=0, index=b)[:512]))


def print_device_report(work,result,ref,transactions,*,show_perf=True):
    p = result["configuration"]
    print(f"ah24_bp：M={p['M']} K={p['K']} N={p['N']}，软件定浮点+整数TPU，{result['schedule']}")
    print(f"root           : {work}")
    print(f"bit_match      : {result['bit_match']} / {result['expected']}")
    print(f"extra_beats    : {result['extra_beats']}")
    print(f"missing_beats  : {result['missing_beats']}")
    print(f"failed checks  : {[key for key,value in result['checks'].items() if not value]}")
    for failure in result["failures"][:6]: print(f"  {failure}")
    print("=== NUMERICAL (quantized cmodel / standard C) ===")
    print(f"max abs error  : {result['max_abs_error']:.9g}" if result['max_abs_error'] is not None else "max abs error  : N/A")
    print("error bound    : "+str(result["checks"]["actual_FP32_C_error_bound"]))
    if show_perf:
        print("=== PERFORMANCE (TPU / UPT0) ===")
        print("upu count      : 8 (4 Heavy + 4 Medm；另用1 TPU)")
        print(f"input num      : {p['products']} products ({result['expected']} outputs)")
        print(f"net throughput : {result['net_throughput']:.4g} cyc/product" if result["net_throughput"] is not None else "net throughput : N/A")
        print(f"e2e start      : cyc={result['e2e_start_cycle']} (UCTL首指令)")
        print(f"e2e end        : cyc={result['e2e_end_cycle']} (原生DSW写请求日志末项)")
        print(f"e2e delay      : {result['e2e_delay']} cycles")
        print(f"e2e throughput : {result['e2e_throughput']:.4g} cyc/product" if result["e2e_throughput"] is not None else "e2e throughput : N/A")
        print(f"TPU steady     : 16 MAC/cycle, {len(result['TPU_windows'])} windows; checked={result['checks']['TPU_steady_16_MAC']}")
        print(f"matrix windows : {result['TPU_matrix_windows']} (含块间等待)")
        print(f"overlap windows: {result['overlap_windows']} (输入至输出的流水活动窗口交集)")
    print("=== SUMMARY ===")
    print(f"bit_match     : {result['bit_match']}")
    print(f"bit_mismatch  : {result['expected']-result['bit_match']-result['missing_beats']}")
    print(f"extra_beats   : {result['extra_beats']}")
    print(f"missing_beats : {result['missing_beats']}")
    print(f"RESULT        : {result['result']}")


def device_main():
    ap = argparse.ArgumentParser(description="ah24参数化TPU BP：无参检查公共流程；--run独立运行")
    ap.add_argument("root",nargs="?",type=Path)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--run-dir",type=Path)
    for key,value in (("m",8),("k",16),("n",8),("fx",10),("fw",10),("fdy",10)):
        ap.add_argument("--"+key,type=int,default=value)
    ap.add_argument("--serial",action="store_true",help="串行对照；默认单UPT核内交叠")
    ap.add_argument("--distribution",choices=("regular","random"),default="regular")
    ap.add_argument("--seed",type=int,default=20261112)
    ap.add_argument("--c-model-root",type=Path,default=os.environ.get("U2CHIP_CMODEL_ROOT") or ROOT/"app/c_model")
    ap.add_argument("-simulator","--simulator",choices=("verilator",),default="verilator")
    ap.add_argument("-defineHW",action="append",default=[])
    ap.add_argument("--no-perf",action="store_true")
    args = ap.parse_args()
    if sys.platform != "linux" or Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        ap.error("请在Ubuntu-26.04使用/usr/bin/python3")
    if any(name != "WAVE_VCD_DISABLE" for name in args.defineHW):
        ap.error("本例只绑定工作区upc_noVCD.vrl，不支持其他硬件宏配置")
    if args.run:
        prog_dir = ROOT.parents[2] / "app" / "aihot" / "ah24_bp"
        if prog_dir.is_dir() and str(prog_dir) not in sys.path:
            sys.path.insert(0, str(prog_dir))
        import ah24_bp_program as program
        p = quant_configuration(args.m,args.k,args.n,args.fx,args.fw,args.fdy,not args.serial)
        from zoneinfo import ZoneInfo
        stamp = dt.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
        work = (args.run_dir or _scratch(stamp+("-serial" if args.serial else "-overlap"))).resolve()
        work.mkdir(parents=True,exist_ok=False)
        tensors = device_inputs(p,args.distribution,args.seed)
        plan,images = (program.build_serial_bp(p) if args.serial else program.build_overlap_bp(p))
        prepare_device(work,p,tensors,plan,program.emit_source(plan,images,public=True))
        ref = quant_reference(args.c_model_root.resolve(),work,p,tensors)
        if not all(ref["checks"].values()): raise ValueError("独立主机数值检查未通过")
        print(f"RUN {work}",flush=True)
        execute_device(work)
    else:
        source = (args.root or args.run_dir or Path.cwd()).resolve()
        plan_file = source/"run/out/ah24_plan.json"
        if not plan_file.is_file() and args.root: plan_file = source/"plan.json"
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        p = plan["configuration"]
        if p.get("profile") != "quantized_tpu_bp_v1": raise ValueError("本次产物不是参数化量化TPU BP")
        derived=quant_configuration(*(p[key] for key in ("M","K","N","fx","fw","fdy")),p["overlap"])
        if any(p.get(key)!=value for key,value in derived.items()): raise ValueError("装配参数派生量不一致")
        images=[prog_hex.words(source, "udm", upt=0, index=i) for i in range(3)]
        if any(len(image)!=1024 for image in images): raise ValueError("原始输入bank镜像不完整")
        tensors = [image[:size] for image,size in zip(images,(p["M"]*p["K"],p["K"]*p["N"],p["M"]*p["N"]))]
        if args.root:
            work = source
            ref = quant_reference(args.c_model_root.resolve(),work,p,tensors,
                                  existing_library=work/"quant_reference.so",save=False)
        else:
            log = Path(os.environ.get("PUT_CASE_LOG") or source/"run/out/run_sim.log")
            console = log.read_text(encoding="utf-8")
            if ">> Simulation End" not in console or "Reached max sim time" in console:
                raise ValueError("公共模型未正常结束")
            if args.run_dir:
                work = source
            else:
                from zoneinfo import ZoneInfo
                stamp = dt.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
                work = (_scratch(stamp+"-public")).resolve()
                (work/"run/in").mkdir(parents=True,exist_ok=False)
                (work/"run/out").mkdir(parents=True,exist_ok=True)
                for path in (source/"run/in").glob("*.hex"):
                    shutil.copy2(path,work/"run/in"/path.name)
                shutil.copy2(plan_file,work/"run/out/ah24_plan.json")
                for name in [*(f"dsw_di{i}.log" for i in range(38)),"dsw_do48.log","dsw_do49.log","uctl_inst.log","dsw_inst.log"]:
                    shutil.copy2(source/"run/out"/name,work/"run/out"/name)
                shutil.copy2(log,work/"simulation.log")
            ref = quant_reference(args.c_model_root.resolve(),work,p,tensors)
    if not args.root:
        metadata = prog_hex.words(work, "udm", upt=0, index=3)[:8]
        if metadata != [p[key] for key in ("M","K","N","fx","fw","fdy")]+[int(p["overlap"]),0x42505431]:
            raise ValueError("实际UDM参数与本次装配计划不一致")
    result,transactions = check_device(work,plan,ref)
    report = io.StringIO()
    with redirect_stdout(report): print_device_report(work,result,ref,transactions,show_perf=not args.no_perf)
    print(report.getvalue(),end="")
    if not args.root:
        (work/"report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        rows = [report.getvalue(),"matrix\tindex\tcycle\taddress\tUPU\tcmodel\tstandard_C\tabs_error\tbound"]
        cursor = 0
        for name,target,standard,bounds in zip(("dX","dW"),ref["output"],ref["standard"],ref["bounds"]):
            for index,(gold,baseline,bound) in enumerate(zip(target,standard,bounds)):
                actual = transactions[cursor] if cursor < len(transactions) else (None,None,None)
                cycle,address,value = actual
                error = abs(f32(value)-f32(baseline)) if value is not None and math.isfinite(f32(value)) else None
                rows.append(f"{name}\t{index}\t{cycle}\t{address}\t{value}\t{gold:08x}\t{baseline:08x}\t{error}\t{bound:.12g}")
                cursor += 1
        text = "\n".join(rows)+"\n"
        (work/"bitmatch.txt").write_text(text,encoding="utf-8")
        Path(__file__).with_name("bitmatch.txt").write_text(text,encoding="utf-8")
    return 0 if result["result"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(quant_main() if "--cmodel-only" in sys.argv[1:] else device_main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}")
        print("RESULT        : FAIL")
        raise SystemExit(1)
