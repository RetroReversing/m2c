from __future__ import annotations
from dataclasses import dataclass
from typing import List

from .asm_file import Function
from .asm_instruction import AsmAddressMode, Macro, Register
from .instruction import Instruction
from .options import Target

_ODD_FPRS = {f"f{i}" for i in range(1, 32, 2)}
_KREGS = {"k0", "k1"}
_PRIV_OR_CACHE = {"mfc0", "mtc0", "cache", "eret", "tlbp", "tlbr", "tlbwi", "tlbwr"}
_BRANCH_LIKELY = {
    "beql",
    "bnel",
    "blezl",
    "bgtzl",
    "bltzl",
    "bgezl",
    "bc1tl",
    "bc1fl",
}
_MIPS3_64 = {
    "ld",
    "sd",
    "daddiu",
    "daddu",
    "dsubu",
    "dsll",
    "dsrl",
    "dsra",
    "dsll32",
    "dsrl32",
    "dsra32",
    "dmult",
    "dmultu",
    "ddiv",
    "ddivu",
}


@dataclass
class CompilerDetection:
    compiler: Target.CompilerEnum
    profile: str
    confidence: str
    signals: List[str]
    is_likely_asm: bool = False


def _has_kreg(ins: Instruction) -> bool:
    for arg in ins.args:
        if isinstance(arg, Register) and arg.register_name in _KREGS:
            return True
        if isinstance(arg, AsmAddressMode) and arg.base.register_name in _KREGS:
            return True
    return False


def _has_odd_single_fpr(ins: Instruction) -> bool:
    if not (
        ins.mnemonic == "lwc1"
        or ins.mnemonic == "swc1"
        or ins.mnemonic.endswith(".s")
    ):
        return False
    return any(
        isinstance(arg, Register) and arg.register_name in _ODD_FPRS
        for arg in ins.args
    )


def detect_mips_compiler(functions: List[Function]) -> CompilerDetection:
    """Heuristically identify the MIPS compiler / hand-written ASM family from parsed functions."""
    priv_or_cache = 0
    kreg_uses = 0
    odd_single_fpr = 0
    mtc1_nop = 0
    mtc1_total = 0
    trunc_total = 0
    trunc_cfc1 = 0
    mips3_64 = 0
    branch_likely = 0
    mfhilo_2nop = 0
    at_fp_loads = 0
    has_fp = False

    for fn in functions:
        insns: List[Instruction] = [
            item for item in fn.body if isinstance(item, Instruction)
        ]
        n = len(insns)
        for i, ins in enumerate(insns):
            mn = ins.mnemonic
            if mn in _PRIV_OR_CACHE:
                priv_or_cache += 1
            if _has_kreg(ins):
                kreg_uses += 1
            if _has_odd_single_fpr(ins):
                odd_single_fpr += 1
            if mn in _MIPS3_64:
                mips3_64 += 1
            if mn in _BRANCH_LIKELY:
                branch_likely += 1

            if (
                mn in ("lwc1", "ldc1", "swc1", "sdc1", "mtc1", "mfc1", "cfc1", "ctc1")
                or mn.endswith((".s", ".d"))
                or mn.startswith(("bc1", "c."))
            ):
                has_fp = True

            if mn == "mtc1":
                mtc1_total += 1
                if i + 1 < n and insns[i + 1].mnemonic == "nop":
                    mtc1_nop += 1
            elif mn in ("trunc.w.s", "trunc.w.d"):
                trunc_total += 1
                if any(
                    insns[j].mnemonic == "cfc1"
                    for j in range(max(0, i - 4), i)
                ):
                    trunc_cfc1 += 1
            elif mn in ("lwc1", "ldc1") and len(ins.args) == 2:
                addr = ins.args[1]
                if isinstance(addr, AsmAddressMode) and addr.base.register_name == "at":
                    at_fp_loads += 1
                elif (
                    isinstance(addr, AsmAddressMode)
                    and isinstance(addr.addend, Macro)
                    and addr.addend.macro_name == "lo"
                    and i > 0
                    and insns[i - 1].mnemonic == "lui"
                    and insns[i - 1].args
                    and insns[i - 1].args[0] == Register("at")
                ):
                    at_fp_loads += 1
            elif mn in ("mfhi", "mflo"):
                if (
                    i + 2 < n
                    and insns[i + 1].mnemonic == "nop"
                    and insns[i + 2].mnemonic == "nop"
                ):
                    mfhilo_2nop += 1

    signals: List[str] = []
    if priv_or_cache > 0 or kreg_uses > 0 or odd_single_fpr >= 4:
        if priv_or_cache:
            signals.append(f"priv_or_cache={priv_or_cache}")
        if kreg_uses:
            signals.append(f"kreg={kreg_uses}")
        if odd_single_fpr >= 4:
            signals.append(f"odd_fpr={odd_single_fpr}")
        return CompilerDetection(
            compiler=Target.CompilerEnum.GCC,
            profile="hand_asm",
            confidence="high",
            signals=signals,
            is_likely_asm=True,
        )

    if mtc1_nop > 0 or trunc_cfc1 > 0 or mips3_64 > 0:
        if mtc1_nop:
            signals.append(f"mtc1_nop={mtc1_nop}")
        if trunc_cfc1:
            signals.append(f"trunc_cfc1={trunc_cfc1}")
        if mips3_64:
            signals.append(f"mips3_64={mips3_64}")
        return CompilerDetection(
            compiler=Target.CompilerEnum.IDO,
            profile="ido53",
            confidence="high",
            signals=signals,
        )

    if mfhilo_2nop >= 2 and not has_fp and branch_likely == 0:
        signals.append(f"mfhilo_2nop={mfhilo_2nop}")
        return CompilerDetection(
            compiler=Target.CompilerEnum.GCC,
            profile="kmc_asn64",
            confidence="high",
            signals=signals,
        )

    if trunc_total > 0 and trunc_cfc1 == 0:
        signals.append(f"native_trunc={trunc_total}")
    if mtc1_total > 0 and mtc1_nop == 0:
        signals.append(f"mtc1_nonop={mtc1_total}")
    if branch_likely > 0:
        signals.append(f"bl={branch_likely}")
    if at_fp_loads > 0:
        signals.append(f"at_fp={at_fp_loads}")
    return CompilerDetection(
        compiler=Target.CompilerEnum.GCC,
        profile="gcc295",
        confidence="high" if signals else "low",
        signals=signals,
    )
