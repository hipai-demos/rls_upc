#!/usr/bin/env python3
"""AH28 FP32 Prefill 检查。主机参考、部署模型和实际 Y 写回分别核对。

修订 2026-12-04，Codex：识别根目录交付版的四 Bank 广播 X 读请求。
修订 2026-12-01，Codex：使用 ah28_mla_prefill_fp32 运行名及同名装配输入记录。
修订 2026-11-30，Codex：性能段输出 mixed 主精度和 Mixed/UPT0-3 部署。
修订 2026-11-05：未实现或缺少参考时只打印简短原因和失败结论。
修订 2026-11-09：增加独立双精度公式、因果性及内存边界的主机 C 检查。
修订 2026-11-19：主机检查读取用例根目录的 FP32 C，设备检查移除历史整数期望值。
修订 2026-11-24，Codex：默认规格绑定实际装载、四 UPT 写回和 UDM 读回。
修订 2026-11-25，Codex：设备检查采用回归的汇总和性能输出，按实测 X 读与 Y 写统计。
修订 2026-11-25：内置部署数值模型、装载布局与原生日志解析，不再依赖 part/ 与 app/test/。
修订 2026-11-26：对齐已批准的 RMSNorm 乘倒数加 RSQRT 与 Softmax 倒数加乘法数值口径。
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
import ctypes as ct
from dataclasses import dataclass
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CASE = "ah28_mla_prefill_fp32"
CASE_REL = Path("app/aihot_fp32/ah28_mla_prefill")
DEFAULT_PRODUCTS = 187_168

FP = ct.POINTER(ct.c_float)
WEIGHT_NAMES = ("Wdkv", "Wuk", "Wuv", "Wdq", "Wuq", "Wqr", "Wkr", "Wo", "q_gamma", "kv_gamma")
WORK_NAMES = ("cq", "Ckv", "Qc", "Qr", "Kc", "Kr", "V", "heads", "scores")


class Shape(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("B", "S", "D", "Dcq", "Dckv", "H", "Dh", "Dr", "Dv")] + [
        ("norm_eps", ct.c_float), ("softmax_scale", ct.c_float)
    ]


class Weights(ct.Structure):
    _fields_ = [(name, FP) for name in WEIGHT_NAMES]


class Workspace(ct.Structure):
    _fields_ = [(name, FP) for name in WORK_NAMES]


class Buffer:
    """按合同容量分配，两端保护字用于发现本用例的越界写。"""

    def __init__(self, values):
        self.count = len(values)
        self.storage = (ct.c_float * (self.count + 2))(12345.5, *values, 12345.5)
        self.ptr = ct.cast(ct.byref(self.storage, ct.sizeof(ct.c_float)), FP)

    def values(self):
        return [self.ptr[i] for i in range(self.count)]

    def check_bounds(self):
        assert self.storage[0] == 12345.5 and self.storage[-1] == 12345.5, "缓冲区越界写"


def make_fixture(dims, seed, input_scale=0.5):
    p = Shape(*dims, 1e-6, 1 / math.sqrt(dims[6] + dims[7]))
    rng = random.Random(seed)
    lengths = dict(zip(WEIGHT_NAMES, (
        p.D * p.Dckv, p.Dckv * p.H * p.Dh, p.Dckv * p.H * p.Dv,
        p.D * p.Dcq, p.Dcq * p.H * p.Dh, p.Dcq * p.H * p.Dr,
        p.D * p.Dr, p.H * p.Dv * p.D, p.Dcq, p.Dckv,
    )))
    data = {name: [rng.uniform(-0.4, 0.4) for _ in range(n)] for name, n in lengths.items()}
    for name in ("q_gamma", "kv_gamma"):
        data[name] = [rng.uniform(0.5, 1.5) for _ in data[name]]
    data["X"] = [rng.uniform(-input_scale, input_scale) for _ in range(p.B * p.S * p.D)]
    # 每个 batch 使用不同的非零起点，表已按位置选择，测试不依赖 C main 的造数。
    angles = [(b * 11 + t * 2 + 3) * 10000 ** (-2 * k / p.Dr)
              for b in range(p.B) for t in range(p.S) for k in range(p.Dr // 2)]
    data["cosv"] = [math.cos(a) for a in angles]
    data["sinv"] = [math.sin(a) for a in angles]
    # 参考与 C 使用完全相同的 binary32 输入，参考中间计算保持双精度。
    return p, {name: [ct.c_float(v).value for v in values] for name, values in data.items()}


def reference(p, data):
    """独立双精度公式；拼完整 Q/K 后做点积，RoPE 用官方偶奇拆分表示。"""
    data = {name: [ct.c_float(v).value for v in values] for name, values in data.items()}

    def linear(rows, name, width):
        w = data[name]
        return [[math.fsum(v * w[k * width + j] for k, v in enumerate(row))
                 for j in range(width)] for row in rows]

    def norm(rows, name):
        return [[v / math.sqrt(math.fsum(x * x for x in row) / len(row) + p.norm_eps)
                 * data[name][i] for i, v in enumerate(row)] for row in rows]

    def rotate(raw, token):
        # 与官方 view(...,Dr/2,2).transpose(...).reshape(...) + rotate_half 相同。
        split = raw[::2] + raw[1::2]
        half = p.Dr // 2
        rotated = [-v for v in split[half:]] + split[:half]
        c = data["cosv"][token * half:(token + 1) * half] * 2
        s = data["sinv"][token * half:(token + 1) * half] * 2
        return [v * cv + rv * sv for v, rv, cv, sv in zip(split, rotated, c, s)]

    output, all_cq, all_ckv = [], [], []
    for b in range(p.B):
        rows = [data["X"][(b * p.S + t) * p.D:(b * p.S + t + 1) * p.D] for t in range(p.S)]
        cq = norm(linear(rows, "Wdq", p.Dcq), "q_gamma")
        ckv = norm(linear(rows, "Wdkv", p.Dckv), "kv_gamma")
        all_cq.extend(v for row in cq for v in row)
        all_ckv.extend(v for row in ckv for v in row)
        qc = linear(cq, "Wuq", p.H * p.Dh)
        qr = linear(cq, "Wqr", p.H * p.Dr)
        kc = linear(ckv, "Wuk", p.H * p.Dh)
        kr = linear(rows, "Wkr", p.Dr)
        values = linear(ckv, "Wuv", p.H * p.Dv)
        head_rows = []
        for t in range(p.S):
            joined = []
            for h in range(p.H):
                q = qc[t][h * p.Dh:(h + 1) * p.Dh] + rotate(
                    qr[t][h * p.Dr:(h + 1) * p.Dr], b * p.S + t)
                logits = []
                for j in range(t + 1):
                    k = kc[j][h * p.Dh:(h + 1) * p.Dh] + rotate(kr[j], b * p.S + j)
                    logits.append(math.fsum(a * v for a, v in zip(q, k)) * p.softmax_scale)
                exps = [math.exp(z - max(logits)) for z in logits]
                probs = [z / math.fsum(exps) for z in exps]
                joined.extend(math.fsum(probs[j] * values[j][h * p.Dv + d] for j in range(t + 1))
                              for d in range(p.Dv))
            head_rows.append(joined)
        output.extend(v for row in linear(head_rows, "Wo", p.D) for v in row)
    return output, all_cq, all_ckv


def execute_c(fn, p, data):
    inputs = {name: Buffer(values) for name, values in data.items()}
    tokens = p.B * p.S
    lengths = (tokens * p.Dcq, tokens * p.Dckv, tokens * p.H * p.Dh,
               tokens * p.H * p.Dr, tokens * p.H * p.Dh, tokens * p.Dr,
               tokens * p.H * p.Dv, tokens * p.H * p.Dv, p.S)
    work = {name: Buffer([0.0] * n) for name, n in zip(WORK_NAMES, lengths)}
    out = Buffer([9876.5] * (tokens * p.D))
    weights = Weights(*(inputs[name].ptr for name in WEIGHT_NAMES))
    workspace = Workspace(*(work[name].ptr for name in WORK_NAMES))
    status = fn(inputs["X"].ptr, ct.byref(weights), ct.byref(p), inputs["cosv"].ptr,
                inputs["sinv"].ptr, ct.byref(workspace), out.ptr)
    assert status == 0, f"C 返回 {status}"
    for buf in (*inputs.values(), *work.values(), out):
        buf.check_bounds()
    return out.values(), {name: buf.values() for name, buf in work.items()}


def assert_close(actual, expected, label):
    assert len(actual) == len(expected), label
    error = max(abs(a - e) for a, e in zip(actual, expected))
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert math.isfinite(a) and abs(a - e) <= 2e-5 + 3e-5 * abs(e), (
            f"{label}[{i}]：C={a:.9g}, 参考={e:.9g}")
    return error


def load_standard(case_dir, cc, library):
    subprocess.run([cc, "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic",
                    "-Werror", "-DAIHOT_NO_MAIN", "-shared", "-fPIC", str(case_dir / "ah28_mla_prefill.c"),
                    "-lm", "-o", str(library)], check=True)
    fn = ct.CDLL(str(library)).mla_fp32
    fn.argtypes = [FP, ct.POINTER(Weights), ct.POINTER(Shape), FP, FP, ct.POINTER(Workspace), FP]
    fn.restype = ct.c_int
    return fn


def check_c(case_dir, cc):
    src = case_dir / "ah28_mla_prefill.c"
    with tempfile.TemporaryDirectory(prefix="codex_ah28_mla_prefill_") as temp:
        build = Path(temp)
        flags = [cc, "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic", "-Werror"]
        subprocess.run([*flags, str(src), "-lm", "-o", str(build / "mla_main")], check=True)
        subprocess.run([str(build / "mla_main")], check=True)
        fn = load_standard(case_dir, cc, build / "mla.so")
        cases = [
            ("默认形状", (1, 16, 64, 24, 16, 4, 16, 8, 12), 28, 0.5),
            ("原双头形状", (1, 8, 32, 12, 8, 2, 16, 8, 12), 34, 0.5),
            ("多 batch 和独立维度", (2, 5, 7, 3, 4, 3, 2, 4, 3), 29, 0.5),
            ("单 token", (1, 1, 5, 2, 3, 2, 3, 2, 4), 30, 0.5),
            ("六维位置分支", (1, 7, 9, 5, 3, 2, 4, 6, 5), 31, 0.5),
            ("epsilon 主导的小输入", (1, 4, 5, 3, 2, 2, 3, 4, 2), 32, 1e-7),
        ]
        worst = 0.0
        for name, dims, seed, amp in cases:
            p, data = make_fixture(dims, seed, amp)
            actual, work = execute_c(fn, p, data)
            expected, cq, ckv = reference(p, data)
            error = assert_close(actual, expected, name)
            assert_close(work["cq"], cq, "Q RMSNorm")
            assert_close(work["Ckv"], ckv, "KV RMSNorm")
            assert abs(math.fsum(work["scores"]) - 1.0) < 1e-6, "Softmax 概率和"
            worst = max(worst, error)
            print(f"{name}：PASS，输出最大绝对误差={error:.9g}")

        p, data = make_fixture((2, 5, 7, 3, 4, 3, 2, 4, 3), 33)
        baseline, _ = execute_c(fn, p, data)
        changed = copy.deepcopy(data)
        for b in range(p.B):
            start = (b * p.S + p.S - 1) * p.D
            changed["X"][start:start + p.D] = [v + 2.0 for v in data["X"][start:start + p.D]]
        future, _ = execute_c(fn, p, changed)
        for b in range(p.B):
            start = b * p.S * p.D
            prefix = baseline[start:start + (p.S - 1) * p.D]
            changed_prefix = future[start:start + (p.S - 1) * p.D]
            assert struct.pack(f"<{len(prefix)}f", *prefix) == struct.pack(
                f"<{len(changed_prefix)}f", *changed_prefix), "未来输入影响过去输出"
        assert baseline != future, "因果性测试扰动未产生效果"
        print("未来输入隔离：PASS，前缀输出逐位不变")

        for b in range(p.B):
            one = copy.copy(p)
            one.B = 1
            single = copy.deepcopy(data)
            for name, width in (("X", p.D), ("cosv", p.Dr // 2), ("sinv", p.Dr // 2)):
                single[name] = data[name][b * p.S * width:(b + 1) * p.S * width]
            result, _ = execute_c(fn, one, single)
            assert result == baseline[b * p.S * p.D:(b + 1) * p.S * p.D], "batch 串扰"
        print("batch 独立性：PASS")

        zero_wo = copy.deepcopy(data)
        zero_wo["Wo"] = [0.0] * len(zero_wo["Wo"])
        assert all(v == 0.0 for v in execute_c(fn, p, zero_wo)[0]), "Wo 未参与输出"
        no_rope = copy.deepcopy(data)
        no_rope["Wqr"] = [0.0] * len(no_rope["Wqr"])
        without_rope, _ = execute_c(fn, p, no_rope)
        assert max(abs(a - b) for a, b in zip(baseline, without_rope)) > 1e-5, "位置分支未参与分数"
        zero_input = copy.deepcopy(data)
        zero_input["X"] = [0.0] * len(zero_input["X"])
        assert all(v == 0.0 for v in execute_c(fn, p, zero_input)[0]), "零输入或 RMSNorm epsilon 错误"
        print("Wo、位置分支和零输入：PASS")

        for name in ("Wuq", "Wuk", "Wqr", "Wkr"):
            data[name] = [v * 200 for v in data[name]]
        actual, _ = execute_c(fn, p, data)
        worst = max(worst, assert_close(actual, reference(p, data)[0], "大分数稳定 Softmax"))
        # 非单位位置表幅值及独立缩放，验证调用方提供的长上下文参数能进入计算。
        data["cosv"] = [v * 1.125 for v in data["cosv"]]
        data["sinv"] = [v * 1.125 for v in data["sinv"]]
        p.softmax_scale *= 1.2
        actual, _ = execute_c(fn, p, data)
        worst = max(worst, assert_close(actual, reference(p, data)[0], "外部位置表和缩放"))
        print("大分数及外部位置表/缩放：PASS")

        # 不合法形状必须在写输出前拒绝；这里只传有效地址，容量不是待测对象。
        buf = Buffer([9876.5])
        weights = Weights(*(buf.ptr for _ in WEIGHT_NAMES))
        workspace = Workspace(*(buf.ptr for _ in WORK_NAMES))
        for field, value in (("Dr", 3), ("S", 0), ("norm_eps", 0), ("softmax_scale", float("nan"))):
            invalid = copy.copy(p)
            setattr(invalid, field, value)
            assert fn(buf.ptr, ct.byref(weights), ct.byref(invalid), buf.ptr, buf.ptr,
                      ct.byref(workspace), buf.ptr) == -1, f"未拒绝非法 {field}"
            assert buf.values() == [9876.5], "非法参数改写输出"
        buf.check_bounds()
        print("非法参数拒绝和各工作区边界：PASS")
        print(f"C 最大绝对误差：{worst:.9g}")
        print("C_RESULT      : PASS（主机 FP32 Prefill，不代表 UPU 通过）")
    return 0


DEFAULT_SHAPE = (1, 16, 64, 24, 16, 4, 16, 8, 12)
DEPLOY_WEIGHTS = {
    "Wdkv": (64, 16), "Wdq": (64, 24), "Wkr": (64, 8),
    "Wuk": (16, 64), "Wuv": (16, 48), "Wqr": (24, 32),
    "Wuq": (24, 64), "Wo": (48, 64),
}
DEPLOY_INPUTS = {
    "X": (1024, 0.5),
    **{name: (k * n, 0.4) for name, (k, n) in DEPLOY_WEIGHTS.items()},
    "kv_gamma": (16, 1.5), "q_gamma": (24, 1.5),
    "cosv": (64, None), "sinv": (64, None),
}
PROJECTIONS = {
    "down": (64, 12, 0), "k": (16, 16, 192), "q": (24, 24, 256),
    "v": (16, 12, 400), "wo": (48, 16, 448),
}
Y_BASE = 640
Y_WORDS = 256
Y_BANK = 4
Y_PORT = 4
ROPE_Q = 800
ROPE_K = 928


def f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fp32(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


def i32(word: int) -> int:
    return word - (1 << 32) if word & 0x80000000 else word


def split_rows(values, width):
    return [values[i:i + width] for i in range(0, len(values), width)]


def f32_to_fixed_ref(words: list[int], fraction: int) -> list[int]:
    if fraction < 0 or fraction > 20:
        raise ValueError(f"f32_to_fixed_ref: 非法 fraction={fraction}")
    limit = (149 - fraction) << 23
    result = []
    for word in words:
        if (word & 0x7fffffff) > limit:
            raise ValueError(f"f32_to_fixed_ref: 输入超出转换范围，fraction={fraction}")
        scaled = math.ldexp(fp32(word), fraction)
        magnitude = abs(scaled)
        integer = math.floor(magnitude)
        rest = magnitude - integer
        if rest > 0.5 or (rest == 0.5 and (integer & 1) != 0):
            integer += 1
        signed = -integer if scaled < 0 else integer
        result.append(signed & 0xffffffff)
    return result


def fixed_to_f32_ref(words: list[int], fraction: int) -> list[int]:
    if fraction < 0 or fraction > 40:
        raise ValueError(f"fixed_to_f32_ref: 非法 fraction={fraction}")
    return [f32_bits(math.ldexp(float(i32(word)), -fraction)) for word in words]


class AluWord(ct.Structure):
    _fields_ = [("y", ct.c_uint32), ("stat", ct.c_uint32)]


def load_alu_primitives(case_dir: Path, cc: str, folder: Path):
    root = next(p for p in case_dir.resolve().parents if (p / "run_all.py").is_file())
    model = root / "app/c_model"
    sources = [model / "src" / name for name in
               ("alu_int.c", "alu_ieee.c", "alu_rtl_fp.c", "alu_sfu.c")]
    library = folder / "alu_primitives.so"
    subprocess.run([cc, "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-I", str(model / "include"),
                    *(str(src) for src in sources), "-lm", "-o", str(library)], check=True)
    lib = ct.CDLL(str(library))
    for name, argc in (("fadd", 3), ("fsub", 3), ("fmul", 3), ("ffma", 4),
                       ("fdiv", 3), ("sfu_alg", 3), ("cordic_alg", 1)):
        fn = getattr(lib, "alu_" + name)
        fn.argtypes = [ct.c_uint32] * argc
        fn.restype = AluWord
    return lib


def validate_inputs(data):
    if set(data) != set(DEPLOY_INPUTS):
        raise ValueError("AH28 输入张量集合与默认规格不符")
    for name, (count, limit) in DEPLOY_INPUTS.items():
        values = data[name]
        if len(values) != count:
            raise ValueError(f"{name} 需要 {count} 个 FP32 字")
        # 0.4 等十进制边界和实际输入都按 binary32 解释。
        bound = math.inf if limit is None else fp32(f32_bits(limit))
        if any(not math.isfinite(v) or abs(v) > bound for v in values):
            raise ValueError(f"{name} 超出有限输入幅值 {bound:.8g}")


class Arithmetic:
    def __init__(self, lib):
        self.lib = lib

    def add(self, a, b):
        return self.lib.alu_fadd(a, b, 0).y

    def sub(self, a, b):
        return self.lib.alu_fsub(a, b, 0).y

    def mul(self, a, b):
        return self.lib.alu_fmul(a, b, 0).y

    def fma(self, a, b, c):
        return self.lib.alu_ffma(a, b, c, 0).y

    def div(self, a, b):
        return self.lib.alu_fdiv(a, b, 0).y

    def dot(self, a, b):
        total = 0
        for x, y in zip(a, b, strict=True):
            total = self.fma(x, y, total)
        return total

    def norm(self, row, gamma, eps):
        total = self.dot(row, row)
        mean = self.mul(total, f32_bits(1 / len(row)))
        inv = self.lib.alu_sfu_alg(1, self.add(mean, eps), 0).y
        return [self.mul(self.mul(x, inv), g) for x, g in zip(row, gamma, strict=True)]

    def rotate(self, row, cos, sin):
        result = []
        for (a, b), c, s in zip(split_rows(row, 2), cos, sin, strict=True):
            result.extend((self.sub(self.mul(a, c), self.mul(b, s)),
                           self.add(self.mul(b, c), self.mul(a, s))))
        return result

    def softmax(self, scores):
        largest = max(scores, key=fp32)
        total = 0
        exp = []
        for score in scores:
            value = self.lib.alu_sfu_alg(3, self.sub(score, largest), 0).y
            exp.append(value)
            total = self.add(total, value)
        inv = self.lib.alu_sfu_alg(0, total, 0).y
        return [self.mul(value, inv) for value in exp]


class CModelInputs(ct.Structure):
    _fields_ = [(name, ct.POINTER(ct.c_uint32)) for name in (
        "X", "Wdkv", "Wuk", "Wuv", "Wdq", "Wuq", "Wqr", "Wkr", "Wo",
        "q_gamma", "kv_gamma", "cosv", "sinv",
    )]


def load_cmodel(case_dir: Path, cc: str, folder: Path):
    root = next(p for p in case_dir.resolve().parents if (p / "run_all.py").is_file())
    model = root / "app/c_model"
    sources = [case_dir / "ah28_mla_prefill_cmodel.c"] + [
        model / "src" / name for name in ("alu_int.c", "alu_ieee.c", "alu_rtl_fp.c", "alu_sfu.c")
    ]
    library = folder / "ah28_cmodel.so"
    subprocess.run([cc, "-std=c11", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-shared", "-fPIC", "-I", str(model / "include"),
                    *(str(src) for src in sources), "-lm", "-o", str(library)], check=True)
    fn = ct.CDLL(str(library)).ah28_mla_prefill_cmodel
    fn.argtypes = [ct.c_int, ct.POINTER(CModelInputs), ct.POINTER(ct.c_uint32)]
    fn.restype = ct.c_int
    return fn


@dataclass(frozen=True)
class Prefill:
    y: list


def evaluate_deployment(cmodel_fn, data, *, groups=4):
    """同一组装载输入的因果前缀，直接调用 ah28_mla_prefill_cmodel.c。"""
    if groups not in range(1, 5):
        raise ValueError("默认规格有四个四行批")
    validate_inputs(data)
    words = {name: (ct.c_uint32 * len(values))(*map(f32_bits, values))
             for name, values in data.items()}
    inputs = CModelInputs(*(words[name] for name, _ in CModelInputs._fields_))
    y_buf = (ct.c_uint32 * (groups * 4 * 64))()
    if cmodel_fn(groups, ct.byref(inputs), y_buf) != 0:
        raise ValueError("AH28 cmodel 返回错误或量化/累加溢出")
    return Prefill(split_rows(list(y_buf), 64))


def projection_layout(role: str):
    """返回默认四 UPT 投影的全局权重宽度与各核列片次序。区间左闭右开。"""
    if role == "down":
        widths = {"Wdkv": 16, "Wdq": 24, "Wkr": 8}
        owners = []
        for u in range(4):
            tail = ("Wdq", 16 + 4 * u, 20 + 4 * u) if u < 2 else ("Wkr", 4 * (u - 2), 4 * (u - 1))
            owners.append([("Wdkv", 4 * u, 4 * u + 4), ("Wdq", 4 * u, 4 * u + 4), tail])
        return widths, owners
    if role == "q":
        return {"Wqr": 32, "Wuq": 64}, [
            [("Wqr", 8 * h, 8 * (h + 1)), ("Wuq", 16 * h, 16 * (h + 1))] for h in range(4)]
    if role == "wo":
        return {"Wo": 64}, [[("Wo", 16 * u, 16 * (u + 1))] for u in range(4)]
    weight, per_head = {"k": ("Wuk", 16), "v": ("Wuv", 12)}[role]
    return {weight: 4 * per_head}, [[(weight, h * per_head, (h + 1) * per_head)] for h in range(4)]


def rope_coefficients(banks, data, base, group, first_frequency, width):
    for row in range(4):
        for p in range(width):
            item = 4 * (4 * group + row) + first_frequency + p
            position = base + 2 * (row * width + p)
            c, s = f32_bits(data["cosv"][item]), f32_bits(data["sinv"][item])
            banks[13].update({position: s ^ 0x80000000, position + 1: s})
            banks[15].update({position: c, position + 1: c})


def initialized_words(data):
    """返回四 UPT 的只读输入位置，保留其余地址给工作区。"""
    validate_inputs(data)
    result = [{b: {} for b in range(16)} for _ in range(4)]
    quantized = {}
    for role in ("down", "k", "q", "v", "wo"):
        width_by_name, owners = projection_layout(role)
        k, n, offset = PROJECTIONS[role]
        for name in width_by_name:
            quantized[name] = f32_to_fixed_ref(list(map(f32_bits, data[name])), 14)
        for u, slices in enumerate(owners):
            for i in range(k):
                weights = [q for name, lo, hi in slices
                           for q in quantized[name][i * width_by_name[name] + lo:
                                                   i * width_by_name[name] + hi]]
                if len(weights) != n:
                    raise ValueError("本地权重列数与投影布局不符")
                for c, value in enumerate(weights):
                    result[u][4 + i % 4][offset + c // 4 * k + i // 4 * 4 + c % 4] = value
    for u, banks in enumerate(result):
        for t in range(16):
            g, r = divmod(t, 4)
            for k in range(64):
                banks[12 + k % 4][64 * g + 4 * (k // 4) + r] = f32_bits(data["X"][64 * t + k])
        for name, off in (("cosv", 256), ("sinv", 320), ("kv_gamma", 384), ("q_gamma", 400)):
            banks[15].update({off + i: f32_bits(v) for i, v in enumerate(data[name])})
        for group in range(4):
            rope_coefficients(banks, data, ROPE_Q + 32 * group, group, 0, 4)
            if u >= 2:
                rope_coefficients(banks, data, ROPE_K + 16 * group, group, 2 * (u - 2), 2)
    return result


def native_log(path: Path) -> list[dict]:
    """解析原生 DSW 端口监控日志，保留原始拍号与握手状态。"""
    rows = []
    for line in path.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 4 or int(fields[0]) != len(rows):
            raise ValueError(f"incomplete or malformed native log: {path}")
        cycle, valid, data, ready = fields
        if valid not in ("0", "1") or ready not in ("0", "1"):
            raise ValueError(f"unknown native handshake: {path}: {line}")
        value = None if any(c in data.lower() for c in "xz") else int(data, 16)
        if valid == "1" and value is None:
            raise ValueError(f"unknown active native data: {path}: {line}")
        rows.append({"cycle": int(cycle), "valid": int(valid), "data": value,
                     "ready": int(ready)})
    if not rows:
        raise ValueError(f"empty native log: {path}")
    return rows


class RoutedTrace:
    """从 noVCD 的 DI 和 DSW 指令日志定位 AH28 端口事务。"""

    def __init__(self, directory: Path, upt: int):
        self.directory = directory
        self.prefix = f"upt{upt}_" if upt else ""
        self.upt = upt
        self.cycles = [-1]
        self.routes = [0]
        self._di = {}
        self._do = {}
        path = directory / f"{self.prefix}dsw_inst.log"
        for line in path.read_text(encoding="ascii").splitlines():
            if not line or line.startswith("#"):
                continue
            at, _, encoded = line.split()
            word = int(encoded, 16)
            dest = (word >> 32) & 31
            if word >> 63 or dest not in range(16, 30):
                continue
            # DSW 的普通 Native REG 写 SDO。当前指令后一拍采用新字段。
            if (word >> 37) & 31:
                raise ValueError(f"UPT{upt} DSW 路由写入不是立即数字")
            cycle = int(at) + 1
            if cycle <= self.cycles[-1]:
                raise ValueError(f"UPT{upt} DSW 路由配置拍重复或倒序")
            shift = 32 * (dest - 16)
            mask = 0xffffffff << shift
            self.cycles.append(cycle)
            self.routes.append((self.routes[-1] & ~mask) | ((word & 0xffffffff) << shift))
        if len(self.cycles) == 1:
            raise ValueError(f"UPT{upt} 缺 DSW 路由指令记录")

    def di(self, number: int):
        if number not in self._di:
            path = self.directory / f"{self.prefix}dsw_di{number}.log"
            self._di[number] = {row["cycle"]: row for row in native_log(path) if row["valid"]}
        return self._di[number]

    def source_at(self, number: int, cycle: int) -> int:
        state = self.routes[bisect_right(self.cycles, cycle) - 1]
        return ((state >> (6 * number)) & 63) - 1

    def do(self, number: int):
        if number not in self._do:
            shift = 6 * number
            sources = {((state >> shift) & 63) - 1 for state in self.routes}
            if any(source >= 38 for source in sources):
                raise ValueError(f"UPT{self.upt} DO{number} 路由含未定义的数据源")
            result = {}
            for source in sorted(sources - {-1}):
                for cycle, word in self.di(source).items():
                    state = self.routes[bisect_right(self.cycles, cycle) - 1]
                    if ((state >> shift) & 63) == source + 1:
                        result[cycle] = word
            self._do[number] = dict(sorted(result.items()))
        return self._do[number]


def output_writes(out, upt, expected):
    return max(check_output_writes(RoutedTrace(out, upt), expected), default=-1)


def check_output_writes(trace, expected):
    upt = trace.upt

    def output_offset(raw):
        mask, off = (raw >> 10) & 0xffff, raw & 1023
        if Y_BASE <= off < Y_BASE + Y_WORDS and mask & (1 << Y_BANK):
            if mask != 1 << Y_BANK or ((raw >> 26) & 3) not in (0, 1):
                raise ValueError(f"UPT{upt} Y 地址不是合法单 bank 请求")
            return off
        return None

    def collect(address, data, response_delta, *, after=-1):
        words = {}
        cycles = []
        for cycle, request in address.items():
            if cycle <= after:
                continue
            offset = output_offset(request["data"])
            if offset is None:
                continue
            delta = response_delta(cycle) if callable(response_delta) else response_delta
            value = data.get(cycle + delta)
            if not request["ready"] or value is None or not value["ready"]:
                raise ValueError(f"UPT{upt} Y 地址 {offset} 的事务未成对完成，拍 {cycle}")
            if offset in words:
                raise ValueError(f"UPT{upt} Y 地址 {offset} 重复")
            words[offset] = value["data"]
            cycles.append(cycle)
        return words, cycles

    wa = 24 + 3 * Y_PORT
    def write_phase(cycle):
        # C1 地址表的 MRD 记录拍比同笔 H3.TX0 数据源晚一拍。
        return -1 if trace.source_at(wa, cycle) == 21 and trace.source_at(wa + 1, cycle) == 6 else 0

    written, write_cycles = collect(trace.do(wa), trace.do(wa + 1), write_phase)
    last = max(write_cycles, default=-1)
    read = {}
    for port in range(16):
        table, _ = collect(trace.do(26 + 3 * port), trace.di(20 + port), 2, after=last)
        if read.keys() & table.keys():
            raise ValueError(f"UPT{upt} Y 地址跨端口重复回读")
        read.update(table)
    for label, actual in (("写请求", written), ("独立 UDM 回读", read)):
        if actual.keys() != expected.keys():
            raise ValueError(f"UPT{upt} {label} Y 地址覆盖 {len(actual)}/{len(expected)}")
        for offset, value in expected.items():
            if actual[offset] != value:
                raise ValueError(f"UPT{upt} {label} Y[{offset - Y_BASE}] "
                                 f"{actual[offset]:08x} != {value:08x}")
    return write_cycles


def first_x_request(trace, words_per_bank, *, require_broadcast=False):
    # v2.1 从 p12 以 mode11 逐偏移广播到 b12..15，每个偏移应恰好读一次。
    broadcast_mask = 0x0C000000 | (0xF000 << 10)
    broadcast = []
    for cycle, request in trace.do(62).items():
        address = request["data"]
        offset = address & 1023
        if (address & ~1023) == broadcast_mask and offset < words_per_bank:
            if not request["ready"]:
                raise ValueError(f"C{cycle} X 读请求遭遇反压")
            broadcast.append((offset, cycle))
    if broadcast or require_broadcast:
        if sorted(offset for offset, _ in broadcast) != list(range(words_per_bank)):
            raise ValueError("X 的四 Bank 各偏移应恰好读取一次")
        return min(cycle for _, cycle in broadcast)

    # v1/v2 以单 Bank 请求读取 X，保留这些版本的计时入口。
    x_masks = {1 << bank for bank in range(12, 16)}
    return min((cycle for port in range(16)
                for cycle, event in trace.do(26 + 3 * port).items()
                if event["data"] >> 10 in x_masks and (event["data"] & 1023) < words_per_bank),
               default=None)


def print_performance(first_x, write_cycles):
    first_y, last_y = min(write_cycles), max(write_cycles)
    net = (last_y - first_y) / DEFAULT_PRODUCTS
    print(f"=== PERFORMANCE ({CASE}) ===")
    print("dtype          : mixed")
    print("core           : Mixed/UPT0-3")
    print("alu count      : 48 (16 Heavy + 16 Medm; 32 UPU cores; 4 TPU)")
    print(f"input num      : {DEFAULT_PRODUCTS} (业务乘积)")
    print(f"result cycles  : {first_y}..{last_y} (Y 写请求)")
    print(f"net throughput : {net:.4g} cyc/product (四 UPT 合计，按业务乘积归一化)")
    print(f"per-alu ii     : {net * 48:.4g} alu*cyc/product")
    if first_x is None:
        print("e2e start      : N/A (缺少 X 读请求)")
        print("e2e end        : N/A")
        print("e2e delay      : N/A")
        print("e2e throughput : N/A")
    else:
        # 与整例端口回放一致，最后一对 Y 写请求接受后一拍提交。
        commit = last_y + 1
        delay = commit - first_x + 1
        print(f"e2e start      : cyc={first_x} (首笔 X 读请求)")
        print(f"e2e end        : cyc={commit} (末笔 Y 提交)")
        print(f"e2e delay      : {delay} cycles")
        print(f"e2e throughput : {delay / DEFAULT_PRODUCTS:.4g} cyc/product")
    print()


def check_deployment(case_dir, args):
    out = Path(args.log0).resolve().parent
    in_dir = out.parent / "in"
    if args.model_only and args.fixture is None:
        p, data = make_fixture(DEFAULT_SHAPE, args.seed)
        groups = args.batches or 4
    else:
        fixture = args.fixture or in_dir / "ah28_mla_prefill_inputs.json"
        payload = json.loads(fixture.read_text(encoding="utf-8"))
        groups, data = payload["batches"], payload["inputs"]
        if args.batches is not None and groups != args.batches:
            raise ValueError("装载输入记录与指定批数不一致")
        p = Shape(*DEFAULT_SHAPE, 1e-6, 1 / math.sqrt(24))

    with tempfile.TemporaryDirectory(prefix="codex_ah28_deploy_") as tmp:
        folder = Path(tmp)
        cmodel_fn = load_cmodel(case_dir, args.cc, folder)
        model = evaluate_deployment(cmodel_fn, data, groups=groups)
        y = [word for row in model.y for word in row]
        standard, _ = execute_c(load_standard(case_dir, args.cc, folder / "mla.so"), p, data)
        maximum = max(abs(fp32(word) - reference) for word, reference in zip(y, standard))
        print(f"标准 FP32 C 对照，{len(y)} 项，最大绝对误差 {maximum:.9g}")
        if args.model_only:
            for g in range(1, groups):
                if evaluate_deployment(cmodel_fn, data, groups=g).y != model.y[:4 * g]:
                    raise ValueError(f"部署模型的前 {g} 批与完整结果不一致")
            print(f"部署模型 {groups} 批因果前缀检查通过")
            print("MODEL_RESULT  : PASS")
            return 0

        expected_inputs = initialized_words(data)
        report_perf = not args.no_perf and groups == 4
        x_requests, y_requests = [], []
        for upt, banks in enumerate(expected_inputs):
            prefix = f"upt{upt}_" if upt else ""
            for bank, expected in banks.items():
                if not expected:
                    continue
                path = in_dir / f"{prefix}udm_mb{bank}_init.hex"
                words = [int(word, 16) for word in path.read_text(encoding="ascii").split()]
                if len(words) != 1024 or any(words[i] != v for i, v in expected.items()):
                    raise ValueError(f"UPT{upt} Bank {bank} 实际装载与输入记录不一致")
            columns = slice(16 * upt, 16 * (upt + 1))
            words = [word for row in model.y for word in row[columns]]
            trace = RoutedTrace(out, upt)
            y_requests.extend(check_output_writes(trace, dict(enumerate(words, Y_BASE))))
            if report_perf:
                first = first_x_request(trace, len(data["X"]) // 4)
                if first is not None:
                    x_requests.append(first)
    if report_perf:
        print_performance(min(x_requests, default=None), y_requests)
    print("=== SUMMARY ===")
    print(f"bit_match     : {len(y)}")
    print("bit_mismatch  : 0")
    print("extra_beats   : 0")
    print("missing_beats : 0")
    print(f"UDM readback  : {len(y)}/{len(y)}")
    print("RESULT        : PASS")
    return 0


def find_case_dir() -> Path:
    here = Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        if (parent / "ah28_mla_prefill.c").is_file():
            return parent
    return here


def main() -> int:
    ap = argparse.ArgumentParser(description="AH28 MLA FP32 Prefill 检查")
    ap.add_argument("root", nargs="?", default=None)
    ap.add_argument("--log0", default="run/out/dsw_di1.log")
    ap.add_argument("--no-perf", action="store_true", help="省略设备性能输出")
    ap.add_argument("--c-only", action="store_true", help="只检查完整 Prefill C，不读取 UPU 输出")
    ap.add_argument("--model-only", action="store_true", help="只检查默认部署模型和因果前缀")
    ap.add_argument("--fixture", type=Path, help="覆盖本次运行的输入记录路径")
    ap.add_argument("--batches", type=int, choices=range(1, 5), help="本次检查的四行批数")
    ap.add_argument("--seed", type=int, default=28, help="部署模型独立检查的默认输入种子")
    ap.add_argument("--cc", default="gcc", help="--c-only 使用的主机 C 编译器")
    args = ap.parse_args()
    case_dir = Path(args.root).resolve() / CASE_REL if args.root else find_case_dir()
    if args.c_only:
        try:
            return check_c(case_dir, args.cc)
        except (AssertionError, OSError, subprocess.CalledProcessError) as error:
            print(f"ERROR: {error}")
            print("C_RESULT      : FAIL")
            return 1
    print(f"CHECK: {CASE}")
    try:
        return check_deployment(case_dir, args)
    except (AssertionError, OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}")
        print("MODEL_RESULT  : FAIL" if args.model_only else "RESULT        : FAIL")
        return 1


if __name__ == "__main__":
    sys.exit(main())
