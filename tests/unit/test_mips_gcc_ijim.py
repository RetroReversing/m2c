import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from m2c.arch_mips import MipsArch
from m2c.asm_file import parse_file
from m2c.compiler_detect import detect_mips_compiler
from m2c.main import parse_flags, run
from m2c.options import Options, Target


def _default_opts() -> Options:
    return parse_flags(["--target", "mips-gcc-c", "dummy.s"])


def _named_io(text: str) -> io.StringIO:
    buf = io.StringIO(text)
    buf.name = "test.s"  # type: ignore[attr-defined]
    return buf


def _run_m2c(src: str, extra_flags: list[str]) -> str:
    with tempfile.TemporaryDirectory(prefix="m2c_ijim_u_") as td:
        sp = Path(td) / "test.s"
        sp.write_text(src, encoding="utf-8")
        out = io.StringIO()
        err = io.StringIO()
        opts = parse_flags([*extra_flags, str(sp)])
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = run(opts)
        assert rc == 0, f"m2c failed: {err.getvalue()}\n{out.getvalue()}"
        return out.getvalue()


class TestMipsGccIjim(unittest.TestCase):
    def test_detect_mips_compiler_ido_vs_gcc295_vs_hand_asm(self) -> None:
        ido_asm = """
glabel ido_fn
  mtc1 $a0, $f4
  nop
  cvt.s.w $f0, $f4
  jr $ra
  nop
"""
        gcc_asm = """
glabel gcc_fn
  lui $at, %hi(ro_f)
  lwc1 $f0, %lo(ro_f)($at)
  trunc.w.s $f2, $f0
  mfc1 $v0, $f2
  jr $ra
  nop
"""
        asm_fn = """
glabel asm_fn
  mfc0 $at, $12
  cache 0x0d, 0($a0)
  jr $ra
  nop
"""
        opts = _default_opts()
        f_ido = parse_file(_named_io(ido_asm), MipsArch(), opts).functions
        d_ido = detect_mips_compiler(f_ido)
        self.assertEqual(d_ido.profile, "ido53")
        self.assertEqual(d_ido.compiler, Target.CompilerEnum.IDO)

        f_gcc = parse_file(_named_io(gcc_asm), MipsArch(), opts).functions
        d_gcc = detect_mips_compiler(f_gcc)
        self.assertEqual(d_gcc.profile, "gcc295")
        self.assertEqual(d_gcc.compiler, Target.CompilerEnum.GCC)

        f_asm = parse_file(_named_io(asm_fn), MipsArch(), opts).functions
        d_asm = detect_mips_compiler(f_asm)
        self.assertEqual(d_asm.profile, "hand_asm")
        self.assertTrue(d_asm.is_likely_asm)

    def test_cli_detect_compiler_emits_banner(self) -> None:
        asm = """
glabel test_cli_det
  mtc1 $a0, $f2
  cvt.s.w $f0, $f2
  trunc.w.s $f4, $f0
  mfc1 $v0, $f4
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips", "--detect-compiler", "--valid-syntax"])
        self.assertIn("/* m2c detected compiler: gcc295 (target=mips-gcc-c", out)

    def test_gcc_utf_double_nop_and_hoist(self) -> None:
        asm_nop = """
glabel utf_double
  mtc1 $a0, $f4
  cvt.d.w $f4, $f4
  bgez $a0, .L_done
  nop
  lui $at, %hi(dbl_two32)
  ldc1 $f0, %lo(dbl_two32)($at)
  add.d $f4, $f4, $f0
.L_done:
  jr $ra
  cvt.s.d $f0, $f4

.section .rodata
glabel dbl_two32
  .word 0x41f00000
  .word 0x00000000
"""
        out_nop = _run_m2c(asm_nop, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto", out_nop)
        self.assertNotIn("dbl_two32", out_nop)
        self.assertRegex(out_nop, r"\(f32\)|\(f64\)")

        asm_hoist = """
glabel utf_hoist
  andi $v0, $a0, 0xFFFF
  mtc1 $v0, $f4
  cvt.d.w $f4, $f4
  bgez $v0, .L_done
  srl $a0, $a0, 16
  lui $at, %hi(dbl_two32)
  ldc1 $f0, %lo(dbl_two32)($at)
  add.d $f4, $f4, $f0
.L_done:
  addu $v0, $a0, $zero
  jr $ra
  nop

.section .rodata
glabel dbl_two32
  .word 0x41f00000
  .word 0x00000000
"""
        out_hoist = _run_m2c(asm_hoist, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto", out_hoist)
        self.assertNotIn("dbl_two32", out_hoist)

    def test_gcc_ftu_single_inline_and_return(self) -> None:
        asm_inline = """
glabel ftu_inline
  lui $at, %hi(flt_two31)
  lwc1 $f2, %lo(flt_two31)($at)
  c.le.s $f2, $f12
  nop
  bc1tl .L_hi
  sub.s $f12, $f12, $f2
  trunc.w.s $f0, $f12
  mfc1 $v0, $f0
  b .L_join
  nop
.L_hi:
  trunc.w.s $f0, $f12
  mfc1 $v0, $f0
  lui $a0, 0x8000
  or $v0, $v0, $a0
.L_join:
  jr $ra
  andi $v0, $v0, 0xFFFF

.section .rodata
glabel flt_two31
  .word 0x4f000000
"""
        out_inline = _run_m2c(asm_inline, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("flt_two31", out_inline)
        self.assertNotIn("0x80000000", out_inline)
        self.assertIn("(u32)", out_inline)

        asm_ret = """
glabel ftu_ret
  lui $at, %hi(flt_two31)
  lwc1 $f2, %lo(flt_two31)($at)
  c.le.s $f2, $f12
  nop
  bc1tl .L_hi
  sub.s $f12, $f12, $f2
  trunc.w.s $f2, $f12
  mfc1 $v1, $f2
  jr $ra
  andi $v0, $v1, 0xFFFF
.L_hi:
  trunc.w.s $f2, $f12
  mfc1 $v1, $f2
  lui $v0, 0x8000
  or $v1, $v1, $v0
  andi $v0, $v1, 0xFFFF
  jr $ra
  nop

.section .rodata
glabel flt_two31
  .word 0x4f000000
"""
        out_ret = _run_m2c(asm_ret, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("flt_two31", out_ret)
        self.assertNotIn("0x80000000", out_ret)
        self.assertIn("(u32)", out_ret)


if __name__ == "__main__":
    unittest.main()
