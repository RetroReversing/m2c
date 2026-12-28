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
    buf.name = "test.s"
    return buf


def _run_m2c(src: str, extra_flags: list[str], context: str = "") -> str:
    with tempfile.TemporaryDirectory(prefix="m2c_ijim_u_") as td:
        sp = Path(td) / "test.s"
        sp.write_text(src, encoding="utf-8")
        flags = list(extra_flags)
        if context:
            cp = Path(td) / "ctx.c"
            cp.write_text(context, encoding="utf-8")
            flags = [*flags, "--context", str(cp)]
        out = io.StringIO()
        err = io.StringIO()
        opts = parse_flags([*flags, str(sp)])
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

    def test_wave30_shared_hi_multi_lo(self) -> None:
        asm = """
glabel shared_hi_fn
  lui $v0, 0x4008
  lwc1 $f0, %lo(symA)($v0)
  addiu $a0, $v0, %lo(symC)
  swc1 $f0, %lo(symB)($v0)
  jal helper_fn
  nop
  jr $ra
  nop
"""
        ctx = """
typedef float f32;
extern f32 symA;
extern f32 symB;
extern f32 symC;
extern void helper_fn(f32 *);
"""
        with tempfile.TemporaryDirectory(prefix="m2c_w30_hi_") as td:
            cp = Path(td) / "ctx.c"
            cp.write_text(ctx, encoding="utf-8")
            out = _run_m2c(
                asm,
                [
                    "--target",
                    "mips-gcc-c",
                    "--valid-syntax",
                    "--no-unk-inference",
                    "--globals",
                    "none",
                    "--context",
                    str(cp),
                ],
            )
        self.assertIn("symB = symA;", out)
        self.assertIn("helper_fn(&symC);", out)
        self.assertNotIn("M2C_FIELD", out)

    def test_wave30_typed_pointer_stride_scaling(self) -> None:
        asm = """
glabel stride_fn
  la $v0, g_tbl
  li $v1, 0
.L_loop:
  lw $t0, 0($v0)
  sw $t0, 0($a0)
  addiu $v1, $v1, 1
  slti $a1, $v1, 4
  bnez $a1, .L_loop
  addiu $v0, $v0, 0x88
  jr $ra
  nop
"""
        ctx = "typedef int s32;\nextern s32 g_tbl;\n"
        with tempfile.TemporaryDirectory(prefix="m2c_w30_st_") as td:
            cp = Path(td) / "ctx.c"
            cp.write_text(ctx, encoding="utf-8")
            out = _run_m2c(
                asm,
                [
                    "--target",
                    "mips-gcc-c",
                    "--valid-syntax",
                    "--no-unk-inference",
                    "--globals",
                    "none",
                    "--context",
                    str(cp),
                ],
            )
        self.assertIn("+= 0x22;", out)
        self.assertNotIn("+= 0x88;", out)

    def test_wave30_modinv_ptr_diff_div(self) -> None:
        asm = """
glabel modinv_fn
  subu $v0, $a0, $a1
  lui $v1, 0x5555
  ori $v1, $v1, 0x5555
  mult $v0, $v1
  mflo $v0
  negu $v0, $v0
  sra $v0, $v0, 3
  lui $t0, 0xb6db
  ori $t0, $t0, 0x6db7
  mult $a2, $t0
  mflo $v1
  sra $v1, $v1, 3
  addu $v0, $v0, $v1
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("/ 24", out)
        self.assertIn("/ 56", out)
        self.assertNotIn("0x55555555", out)
        self.assertNotIn("0xB6DB6DB7", out)

    def test_wave30_prologue_u8_u16_promotion(self) -> None:
        asm = """
glabel promo_fn
  andi $s0, $a0, 0xff
  andi $s1, $a1, 0xffff
  sltiu $v0, $s0, 5
  beqz $v0, .L_end
  nop
  addu $v0, $s0, $s1
  jr $ra
  nop
.L_end:
  jr $ra
  li $v0, 0
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertRegex(out, r"promo_fn\(u8 arg0,\s*u16 arg1\)")
        self.assertNotIn("0xFF", out)

    def test_wave30_cross_block_dom_stack_arg(self) -> None:
        asm = """
glabel dom_stk_fn
  addiu $sp, $sp, -0x28
  sw $ra, 0x24($sp)
  sw $s0, 0x20($sp)
  move $s0, $a1
  sw $s0, 0x10($sp)
  beqz $a0, .L_alt
  move $a1, $a0
  li $a0, 1
  jal ext_5arg
  nop
  b .L_done
  nop
.L_alt:
  li $a0, 2
  jal ext_5arg
  nop
.L_done:
  lw $s0, 0x20($sp)
  lw $ra, 0x24($sp)
  jr $ra
  addiu $sp, $sp, 0x28
"""
        ctx = "typedef int s32;\nextern void ext_5arg(s32, s32, s32, s32, s32);\n"
        with tempfile.TemporaryDirectory(prefix="m2c_w30_stk_") as td:
            cp = Path(td) / "ctx.c"
            cp.write_text(ctx, encoding="utf-8")
            out = _run_m2c(
                asm, ["--target", "mips-gcc-c", "--valid-syntax", "--context", str(cp)]
            )
        self.assertNotIn("Unable to find stack arg", out)

    def test_wave30_trivial_return_collapse(self) -> None:
        asm = """
glabel ret_collapse_fn
  beqz $a0, .L_ret_neg
  nop
  beqz $a1, .L_ret_neg
  nop
  jr $ra
  li $v0, 1
.L_ret_neg:
  jr $ra
  li $v0, -1
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto", out)
        self.assertNotIn("Duplicate return node", out)
        self.assertIn("return -1;", out)

    def test_wave30_hoisted_gcc_ftu_double(self) -> None:
        asm = """
glabel ftu_dbl_hoist
  beqz $a0, .L_exit
  lui $a1, 0x8000
  la $v1, g_voices
.L_loop:
  lbu $v0, 8($v1)
  beqzl $v0, .L_next
  addiu $a0, $a0, -1
  ldc1 $f0, 0($v1)
  lui $at, %hi(dbl_2e31)
  ldc1 $f2, %lo(dbl_2e31)($at)
  lw $v0, 12($v1)
  c.le.d $f2, $f0
  nop
  bc1t .L_big
  sw $v0, 16($v1)
  trunc.w.d $f2, $f0
  mfc1 $v0, $f2
  j .L_join
  sw $v0, 12($v1)
.L_big:
  sub.d $f0, $f0, $f2
  trunc.w.d $f2, $f0
  mfc1 $v0, $f2
  or $v0, $v0, $a1
  sw $v0, 12($v1)
.L_join:
  addiu $a0, $a0, -1
.L_next:
  bnez $a0, .L_loop
  addiu $v1, $v1, 0x60
.L_exit:
  jr $ra
  nop

.section .rodata
glabel dbl_2e31
  .word 0x41e00000
  .word 0x00000000
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("dbl_2e31", out)
        self.assertNotIn("0x80000000", out)
        self.assertIn("(u32)", out)

    def test_wave30_synth_structs_flag(self) -> None:
        asm = """
glabel synth_fn
  lw $v0, 0x10($a0)
  lwc1 $f0, 0x14($a0)
  sw $v0, 0x8($a0)
  cvt.s.w $f2, $v0
  add.s $f0, $f0, $f2
  jr $ra
  swc1 $f0, 0x14($a0)
"""
        out = _run_m2c(
            asm,
            [
                "--target",
                "mips-gcc-c",
                "--valid-syntax",
                "--no-unk-inference",
                "--globals",
                "none",
                "--synth-structs",
            ],
        )
        self.assertIn("typedef struct M2cAutoStruct_synth_fn_arg0", out)
        self.assertIn("arg0->f_0x14", out)
        self.assertNotIn("M2C_FIELD", out)

    def test_wave31_synth_structs_bare_deref_and_unk(self) -> None:
        from m2c.main import _synthesize_structs_in_c

        c_src = (
            "s32 synth_v2(void *arg0, s32 *arg1, s32 arg2) {\n"
            "    s32 *temp_v0;\n"
            "\n"
            "    temp_v0 = arg1;\n"
            "    *arg1 = *temp_v0 * arg2;\n"
            "    M2C_FIELD(arg1, f32 *, 4) = 1.5f;\n"
            "    M2C_FIELD(arg0, M2C_UNK **, 0) = NULL;\n"
            "    M2C_FIELD(arg0, M2C_UNK32 *, 4) = arg2;\n"
            "    return arg1 != NULL;\n"
            "}\n"
        )
        out = _synthesize_structs_in_c(c_src, "synth_v2")
        self.assertIn("typedef struct M2cAutoStruct_synth_v2_arg0", out)
        self.assertIn("typedef struct M2cAutoStruct_synth_v2_arg1", out)
        self.assertIn("void *f_0x0;", out)
        self.assertIn("s32 f_0x4;", out)
        self.assertIn("arg1->f_0x0 =", out)
        self.assertIn("arg1->f_0x4 = 1.5f;", out)
        self.assertIn("arg0->f_0x0 = NULL;", out)
        self.assertIn("arg0->f_0x4 = arg2;", out)
        self.assertNotIn("M2C_FIELD", out)
        self.assertIn("s32 *temp_v0;", out)

    def test_wave31_ast_ftu_and_utf_collapse(self) -> None:
        asm = """
glabel ast_ftu_utf
  lui $at, %hi(flt_2e31)
  lwc1 $f4, %lo(flt_2e31)($at)
  lui $s0, 0x8000
  c.le.s $f4, $f12
  nop
  bc1t .L_ftu1_hi
  nop
  trunc.w.s $f2, $f12
  j .L_ftu1_join
  mfc1 $v0, $f2
.L_ftu1_hi:
  sub.s $f0, $f12, $f4
  trunc.w.s $f2, $f0
  mfc1 $v0, $f2
  or $v0, $v0, $s0
.L_ftu1_join:
  sb $v0, 0x10($a0)
  bgez $a1, .L_utf_pos
  nop
  cvt.s.w $f0, $a1
  lui $at, %hi(flt_2e32)
  lwc1 $f2, %lo(flt_2e32)($at)
  j .L_utf_done
  add.s $f0, $f0, $f2
.L_utf_pos:
  cvt.s.w $f0, $a1
.L_utf_done:
  jr $ra
  swc1 $f0, 0x14($a0)

.section .rodata
glabel flt_2e31
  .word 0x4f000000
glabel flt_2e32
  .word 0x4f800000
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("0x80000000", out)
        self.assertNotIn("2.1474836", out)
        self.assertNotIn("4.2949673", out)
        self.assertIn("(u32)", out)
        self.assertIn("(f32) (u32)", out)

    def test_wave31_gcc_bool_bitwise_fold(self) -> None:
        asm = """
glabel bool_bit_fold
  slti $v0, $a0, 4
  slti $v1, $a1, 8
  and $v0, $v0, $v1
  bnez $v0, .L_hit
  nop
  jr $ra
  li $v0, 0
.L_hit:
  jr $ra
  li $v0, 1
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn(") & (", out)
        self.assertTrue("||" in out or "&&" in out, out)

    def test_wave31_branchless_max0_and_min0(self) -> None:
        asm = """
glabel max0_fold
  nor $v0, $a0, $zero
  sra $v0, $v0, 31
  jr $ra
  and $v0, $a0, $v0
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("? 0 : arg0", out)
        self.assertNotIn("~arg0", out)

    def test_wave31_diamond_phi_stack_arg(self) -> None:
        asm = """
glabel diamond_stk
  addiu $sp, $sp, -0x20
  sw $ra, 0x1c($sp)
  beqz $a0, .L_else
  nop
  li $v0, 10
  b .L_call
  sw $v0, 0x10($sp)
.L_else:
  li $v0, 20
  sw $v0, 0x10($sp)
.L_call:
  move $a0, $zero
  move $a1, $zero
  move $a2, $zero
  jal helper_fn5
  move $a3, $zero
  lw $ra, 0x1c($sp)
  jr $ra
  addiu $sp, $sp, 0x20
"""
        ctx = "typedef int s32;\nextern void helper_fn5(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4);\n"
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"], context=ctx)
        self.assertNotIn("Unable to find stack arg", out)
        self.assertIn("helper_fn5(", out)

    def test_wave31_loop_break_and_safe_continue(self) -> None:
        asm = """
glabel loop_brk
  li $v0, 0
.L_loop:
  lw $v1, 0($a0)
  beqz $v1, .L_exit
  nop
  bnez $a1, .L_latch
  nop
  addiu $v0, $v0, 1
.L_latch:
  addiu $a0, $a0, 4
  bnez $a0, .L_loop
  nop
.L_exit:
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("break;", out)
        self.assertNotIn("continue;", out)

    def test_wave32_synth_structs_const_offset_and_stack_vec3(self) -> None:
        from m2c.main import _synthesize_structs_in_c

        c_src = (
            "void vec_recv(void *arg0, f32 arg1) {\n"
            "    f32 sp10;\n"
            "    f32 sp14;\n"
            "    f32 sp18;\n"
            "\n"
            "    sp10 = arg1;\n"
            "    sp14 = 0.0f;\n"
            "    sp18 = arg1;\n"
            "    M2C_FIELD(arg0, s32 *, 0) = 1;\n"
            "    M2C_FIELD(arg0, s32 *, 0x2C) = 2;\n"
            "    os_recv_mesg(arg0 + 0x2C, (s32) &sp10);\n"
            "}\n"
        )
        out = _synthesize_structs_in_c(c_src, "vec_recv")
        self.assertIn("typedef struct M2cAutoStruct_vec_recv_arg0", out)
        self.assertIn("arg0->f_0x2C = 2;", out)
        self.assertIn("(&arg0->f_0x2C)", out)
        self.assertIn("f32 sp10[3];", out)
        self.assertIn("sp10[0] = arg1;", out)
        self.assertIn("sp10[2] = arg1;", out)
        self.assertIn("sp10);", out)
        self.assertNotIn("&sp10", out)

    def test_wave32_ftu_mask_hoisted_var_and_sunk_stmt(self) -> None:
        asm = """
glabel ftu_variants
  lui $t0, 0x8000
  lui $at, %hi(flt_2e31)
  lwc1 $f4, %lo(flt_2e31)($at)
  li $t1, 1
  c.le.s $f4, $f12
  nop
  bc1t .L_big
  nop
  trunc.w.s $f2, $f12
  mfc1 $v0, $f2
  andi $v0, $v0, 0xFFFF
  j .L_done
  sw $t1, 4($a0)
.L_big:
  sub.s $f0, $f12, $f4
  trunc.w.s $f2, $f0
  mfc1 $v0, $f2
  or $v0, $v0, $t0
  andi $v0, $v0, 0xFFFF
  sw $t1, 4($a0)
.L_done:
  jr $ra
  sw $v0, 0($a0)

.section .rodata
glabel flt_2e31
  .word 0x4f000000
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("(u32)", out)
        self.assertNotIn("2.1474836", out)
        self.assertNotIn("0x80000000", out)

    def test_wave32_assign_goto_return_collapse(self) -> None:
        asm = """
glabel assign_ret
  beqz $a0, .L_zero
  nop
  li $v0, 10
  j .L_end
  nop
.L_zero:
  addiu $a1, $a1, 1
  beqz $a1, .L_neg
  nop
  li $v0, 20
  j .L_end
  nop
.L_neg:
  li $v0, -1
.L_end:
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("return 0xA;", out)
        self.assertIn("return 0x14;", out)
        self.assertNotIn("goto block_", out)

    def test_wave32_uncond_backedge_loop_break(self) -> None:
        asm = """
glabel uncond_loop
  li $v0, 0
.L_hdr:
  lw $v1, 0($a0)
  beqz $v1, .L_after
  nop
  addiu $v0, $v0, 1
  j .L_hdr
  addiu $a0, $a0, 4
.L_after:
  jr $ra
  addiu $v0, $v0, 5
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto loop_", out)
        self.assertIn("break;", out)
        self.assertIn("while (", out)

    def test_wave32_if_not_else_swap_and_redundant_cast(self) -> None:
        asm = """
glabel pol_swap
  beqz $a0, .L_else
  lh $v1, 0($a1)
  addiu $v0, $zero, 1
  j .L_join
  sh $v1, 2($a1)
.L_else:
  addiu $v0, $zero, 2
  sh $v1, 4($a1)
.L_join:
  addiu $v0, $v0, 3
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("(s32) (s16)", out)
        # Verify UnaryOp('!') + else swap explicitly at AST level too
        from m2c.if_statements import Body, IfElseStatement, SimpleStatement
        from m2c.options import Formatter
        from m2c.translate import BinaryOp, GlobalSymbol, Literal, UnaryOp
        from m2c.types import Type

        fmt = Formatter(valid_syntax=True, fold_gcc_bool_bitwise=True)
        sym_e = GlobalSymbol("g_flags", Type.s32())
        neg_c = UnaryOp("!", BinaryOp.int(sym_e, "&", Literal(4)), Type.boolean())
        ib = Body(False, [SimpleStatement("x = 1;")])
        eb = Body(False, [SimpleStatement("x = 2;")])
        swapped = IfElseStatement(neg_c, ib, eb).format(fmt)
        self.assertIn("if (g_flags & 4)", swapped)
        self.assertNotIn("if (!(", swapped)
        self.assertLess(swapped.index("x = 2;"), swapped.index("x = 1;"))

    def test_wave32_branchless_ternary_or_xor(self) -> None:
        asm = """
glabel tern_or
  andi $v0, $a0, 4
  sltu $v0, $zero, $v0
  subu $v0, $zero, $v0
  andi $v0, $v0, 0x117
  jr $ra
  ori $v0, $v0, 0x115
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("?", out)
        self.assertNotIn("-((arg0 & 4)", out)

    def test_wave39_typed_global_byte_offset_scaling(self) -> None:
        asm = """
glabel byte_scale_fn
  sll $v0, $a0, 1
  addu $v0, $v0, $a0
  sll $v0, $v0, 1
  lui $at, %hi(tbl_s16)
  addiu $at, $at, %lo(tbl_s16)
  addu $v0, $v0, $at
  lb $v1, 2($v0)
  sll $t0, $a1, 2
  addu $t1, $a2, $t0
  lw $t2, 0($t1)
  addu $v0, $v1, $t2
  addiu $a3, $zero, 1
  sll $t3, $a1, 1
  lui $at, %hi(tbl_s32)
  addiu $at, $at, %lo(tbl_s32)
  addu $t4, $at, $t3
  jr $ra
  sw $a3, 0($t4)
"""
        ctx = (
            "typedef short s16;\n"
            "typedef int s32;\n"
            "extern s16 tbl_s16;\n"
            "extern s32 tbl_s32;\n"
            "s32 byte_scale_fn(s32, s32, s32 *);\n"
        )
        out = _run_m2c(
            asm,
            [
                "--target",
                "mips-gcc-c",
                "--valid-syntax",
                "--no-unk-inference",
                "--globals",
                "none",
            ],
            context=ctx,
        )
        self.assertIn("(unsigned char *)&tbl_s16", out)
        self.assertRegex(
            out,
            r"\(s32 \*\)\(\(unsigned char \*\)&tbl_s32|\(\(s32 \*\)\(\(unsigned char \*\)&tbl_s32",
        )
        self.assertIn("arg2[arg1]", out)
        self.assertNotIn("(arg1 * 4)", out)

        asm_ptr = """
glabel ptr_scale_ret
  sll $t0, $a1, 2
  jr $ra
  addu $v0, $a0, $t0
"""
        ctx_ptr = "typedef int s32;\ns32 *ptr_scale_ret(s32 *, s32);\n"
        out_ptr = _run_m2c(
            asm_ptr,
            [
                "--target",
                "mips-gcc-c",
                "--valid-syntax",
                "--no-unk-inference",
                "--globals",
                "none",
            ],
            context=ctx_ptr,
        )
        self.assertIn("&arg0[arg1]", out_ptr)
        self.assertNotIn("(arg1 * 4)", out_ptr)

    def test_wave39_f32_priority_lw_lwc1_and_sw_zero(self) -> None:
        asm = """
glabel pos_and_init
  beqz $a1, .L_flt
  nop
  lw $v0, 0($a2)
  sw $v0, 0($a0)
  lw $v1, 4($a2)
  sw $v1, 4($a0)
  lw $v0, 8($a2)
  sw $v0, 8($a0)
  b .L_imm
  nop
.L_flt:
  lwc1 $f0, 0($a2)
  swc1 $f0, 0($a0)
  lwc1 $f2, 4($a2)
  swc1 $f2, 4($a0)
  lwc1 $f0, 8($a2)
  swc1 $f0, 8($a0)
.L_imm:
  beqz $a3, .L_zero
  nop
  lui $at, %hi(ro_two)
  lwc1 $f4, %lo(ro_two)($at)
  b .L_done
  swc1 $f4, 0x10($a0)
.L_zero:
  sw $zero, 0x10($a0)
.L_done:
  jr $ra
  nop

.section .rodata
glabel ro_two
  .word 0x40000000
"""
        out = _run_m2c(
            asm,
            [
                "--target",
                "mips-gcc-c",
                "--valid-syntax",
                "--no-unk-inference",
                "--globals",
                "none",
                "--synth-structs",
            ],
        )
        self.assertIn("f32 f_0x0;", out)
        self.assertIn("f32 f_0x10;", out)
        self.assertIn("2.0f", out)
        self.assertNotIn("M2C_UNK32", out)
        self.assertNotIn("0x40000000", out)

    def test_wave39_indexed_struct_array_synth(self) -> None:
        from m2c.main import _synthesize_structs_in_c

        c_src = (
            "s32 arr_fn(void *arg0, s32 arg1) {\n"
            "    s8 a;\n"
            "    s32 b;\n"
            "    s32 temp_v0;\n"
            "\n"
            "    a = M2C_FIELD(((s32 *)((unsigned char *)&tbl_h + (arg1 * 6))), s8 *, 2);\n"
            "    M2C_FIELD((arg0 + (arg1 * 0x14)), s32 *, 8) = (s32) a;\n"
            "    temp_v0 = arg1 * 0x14;\n"
            "    b = M2C_FIELD((arg0 + temp_v0), s32 *, 0xC);\n"
            "    return b;\n"
            "}\n"
        )
        out = _synthesize_structs_in_c(c_src, "arr_fn")
        self.assertIn("typedef struct M2cAutoElem_arr_fn_tbl_h", out)
        self.assertIn("typedef struct M2cAutoElem_arr_fn_arg0", out)
        self.assertIn("M2cAutoElem_arr_fn_arg0 *arg0", out)
        self.assertIn("[arg1].f_0x2", out)
        self.assertIn("arg0[arg1].f_0x8 =", out)
        self.assertIn("arg0[arg1].f_0xC", out)
        self.assertNotIn("M2C_FIELD", out)

    def test_wave39_hi_consumed_and_bitwise_lvalue_fold(self) -> None:
        asm = """
glabel hi_ret_and_lval
  addiu $sp, $sp, -0x18
  sw $ra, 0x14($sp)
  lui $a1, 0x4004
  jal callee_fn
  lw $a0, %lo(g_arg)($a1)
  lui $v0, %hi(g_flt_acc)
  lwc1 $f0, %lo(g_flt_acc)($v0)
  add.s $f0, $f0, $f12
  swc1 $f0, %lo(g_flt_acc)($v0)
  sll $v1, $a0, 2
  lui $t0, %hi(g_word_tbl)
  addiu $t0, $t0, %lo(g_word_tbl)
  addu $v1, $v1, $t0
  lwc1 $f2, 0($v1)
  add.s $f0, $f0, $f2
  lw $ra, 0x14($sp)
  jr $ra
  addiu $sp, $sp, 0x18
"""
        ctx = (
            "typedef int s32;\n"
            "typedef float f32;\n"
            "extern s32 g_arg;\n"
            "extern f32 g_flt_acc;\n"
            "extern s32 g_word_tbl;\n"
            "extern f32 hi_ret_and_lval(s32, f32);\n"
        )
        out = _run_m2c(
            asm,
            [
                "--target",
                "mips-gcc-c",
                "--valid-syntax",
                "--no-unk-inference",
                "--globals",
                "none",
            ],
            context=ctx,
        )
        self.assertIn("f32 hi_ret_and_lval(", out)
        self.assertNotIn("0x40040000", out)
        self.assertNotIn("M2C_BITWISE", out)
        self.assertIn("(*(f32 *)", out)

    def test_wave39_stacked_label_or_chain_collapse(self) -> None:
        asm = """
glabel or_chain_fn
  beq $a0, $a1, .L_second
  nop
  b .L_body
  nop
.L_second:
  beq $a2, $a3, .L_done
  nop
.L_body:
  sw $zero, 0($a0)
.L_done:
  jr $ra
  nop
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto block_", out)
        self.assertNotRegex(out, r"block_\d+:")
        self.assertIn("||", out)

    def test_wave39_same_val_early_return_and_fallthrough_goto(self) -> None:
        asm = """
glabel same_ret_fn
  beqz $a0, .L_ret0
  nop
  bnez $a1, .L_ret1
  nop
  jal helper_void
  nop
.L_ret1:
  jr $ra
  li $v0, 1
.L_ret0:
  jr $ra
  li $v0, 0
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("goto", out)
        self.assertNotIn("Duplicate return node", out)
        self.assertEqual(out.count("return 1;"), 1, out)
        self.assertIn("helper_void();", out)

    def test_switch_deferred_shared_early_return(self) -> None:
        asm = """
.section .rodata
jtbl_sw:
  .word .L_c0
  .word .L_ret_m1
  .word .L_c2
  .word .L_ret_m1
  .word .L_c4
  .word .L_ret_m1

.section .text
glabel sw_shared_ret
  addiu $sp, $sp, -0x20
  sw $ra, 0x18($sp)
  bnez $a0, .L_ret_m1
  nop
  sltiu $v0, $a1, 6
  beqz $v0, .L_def
  sll $a1, $a1, 2
  lui $t0, %hi(jtbl_sw)
  addiu $t0, $t0, %lo(jtbl_sw)
  addu $t0, $t0, $a1
  lw $t0, ($t0)
  jr $t0
  nop
.L_c0:
  jal helper_a
  nop
  b .L_done
  li $v0, 1
.L_c2:
  jal helper_b
  nop
  b .L_done
  li $v0, 2
.L_c4:
  jal helper_c
  nop
.L_def:
  li $v0, 3
.L_done:
  lw $ra, 0x18($sp)
  jr $ra
  addiu $sp, $sp, 0x20
.L_ret_m1:
  li $v0, -1
  lw $ra, 0x18($sp)
  jr $ra
  addiu $sp, $sp, 0x20
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        sw_pos = out.find("switch (")
        self.assertGreater(sw_pos, 0, out)
        before_sw = out[:sw_pos]
        self.assertNotIn("case ", before_sw, out)
        self.assertNotIn("default:", before_sw, out)
        self.assertIn("case 1:", out[sw_pos:], out)
        self.assertIn("case 3:", out[sw_pos:], out)
        self.assertIn("case 5:", out[sw_pos:], out)

    def test_local_var_read_only_declared(self) -> None:
        asm = """
glabel ro_stack_vec
  addiu $sp, $sp, -0x20
  sw $ra, 0x18($sp)
  jal fill_vec
  addiu $a0, $sp, 0x10
  lwc1 $f0, 0x14($sp)
  lw $ra, 0x18($sp)
  jr $ra
  addiu $sp, $sp, 0x20
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("sp14;", out, out)

    def test_valid_syntax_safe_deref_and_ptr_ops(self) -> None:
        from m2c.options import Formatter
        from m2c.translate import (
            AddressOf,
            BinaryOp,
            Cast,
            GlobalSymbol,
            Literal,
            SecondF64Half,
            StructAccess,
            UnaryOp,
            Var,
            format_assignment,
        )
        from m2c.types import Type

        fmt = Formatter(valid_syntax=True)
        # Offset-0 deref of s32 sum or void * must emit M2C_FIELD, not bare `*`
        v_int = GlobalSymbol("x_int", Type.s32())
        sa_int = StructAccess(
            v_int, 0, target_size=2, field_path=[0], stack_info=None, type=Type.u16()
        )
        self.assertEqual(sa_int.format(fmt), "M2C_FIELD(x_int, u16 *, 0)")

        v_voidp = GlobalSymbol("p_void", Type.ptr())
        sa_void = StructAccess(
            v_voidp, 0, target_size=4, field_path=[0], stack_info=None, type=Type.s32()
        )
        self.assertEqual(sa_void.format(fmt), "M2C_FIELD(p_void, s32 *, 0)")

        # ptr + ptr and ptr & mask must cast to valid C
        p1 = GlobalSymbol("p1", Type.ptr(Type.u16()))
        p2 = GlobalSymbol("p2", Type.ptr(Type.s32()))
        add_pp = BinaryOp(p1, "+", p2, Type.ptr(Type.s32()))
        self.assertEqual(add_pp.format(fmt), "((unsigned char *)(p1) + (s32)(p2))")

        and_pm = BinaryOp(v_voidp, "&", Literal(0xFFFF), Type.s32())
        self.assertEqual(and_pm.format(fmt), "((s32)(p_void) & 0xFFFF)")

        neg_p = UnaryOp("-", v_voidp, Type.s32())
        self.assertEqual(neg_p.format(fmt), "-(s32)(p_void)")

        # float <-> pointer reinterpret / explicit casts must not directly cast ptr <-> float
        g_sym = GlobalSymbol("g_val", Type.s32())
        c_p2f = Cast(
            AddressOf(g_sym, Type.ptr(Type.s32())),
            Type.f32(),
            reinterpret=True,
            silent=False,
        )
        self.assertEqual(c_p2f.format(fmt), "M2C_BITWISE(f32, (s32)(&g_val))")

        c_p2d = Cast(
            AddressOf(g_sym, Type.ptr(Type.s32())),
            Type.f64(),
            reinterpret=False,
            silent=False,
        )
        self.assertEqual(c_p2d.format(fmt), "(f64) (s32) (&g_val)")

        # SecondF64Half emits valid C under --valid-syntax
        self.assertEqual(
            SecondF64Half().format(fmt), "M2C_ERROR(/* second half of f64 */)"
        )

        # Dead saved_reg_* assignment is elided as a null statement
        saved = GlobalSymbol("saved_reg_s7", Type.s32())
        dst = GlobalSymbol("var_s7", Type.s32())
        self.assertEqual(
            format_assignment(dst, saved, fmt), "; /* var_s7 = saved_reg_s7; */"
        )

    def test_valid_syntax_bare_sp_and_mismatched_extern_arity(self) -> None:
        asm = """
glabel sp_and_arity
  addiu $sp, $sp, -0x40
  sw $ra, 0x38($sp)
  sw $s0, 0x34($sp)
  sll $v0, $a0, 2
  addu $v0, $sp, $v0
  lw $s0, 0x10($v0)
  beqz $a1, .L_one_arg
  nop
  move $a0, $s0
  jal var_callee
  li $a1, 5
  b .L_done
  nop
.L_one_arg:
  jal var_callee
  move $a0, $s0
.L_done:
  lw $s0, 0x34($sp)
  lw $ra, 0x38($sp)
  jr $ra
  addiu $sp, $sp, 0x40
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertIn("u8 sp[0x40];", out, out)
        self.assertIn("var_callee();", out, out)

    def test_valid_syntax_saved_reg_phi_elided(self) -> None:
        asm = """
glabel saved_phi
  addiu $sp, $sp, -0x20
  sw $ra, 0x18($sp)
  sw $s0, 0x14($sp)
  beqz $a0, .L_skip
  nop
  li $s0, 7
.L_skip:
  beqz $a1, .L_ret
  nop
  jal use_val
  move $a0, $s0
.L_ret:
  lw $s0, 0x14($sp)
  lw $ra, 0x18($sp)
  jr $ra
  addiu $sp, $sp, 0x20
"""
        out = _run_m2c(asm, ["--target", "mips-gcc-c", "--valid-syntax"])
        self.assertNotIn("= saved_reg_s0;\n", out, out)
        self.assertIn("/* var_s0 = saved_reg_s0; */", out, out)

    def test_valid_syntax_non_int_switch_and_jtbl_ref(self) -> None:
        from m2c.if_statements import Body, Context, SwitchIndex, SwitchStatement
        from m2c.options import Formatter, Options
        from m2c.translate import GlobalSymbol, SwitchControl
        from m2c.types import Type

        fmt = Formatter(valid_syntax=True)
        ctrl = SwitchControl(
            control_expr=GlobalSymbol("arg2", Type.ptr()),
            offset=0,
            jump_table=None,
            num_cases=2,
            is_irregular=True,
        )

        # Dummy context with 1 switch so to_comment returns None
        class _DummyCtx:
            switch_nodes = {None: 0}

        sw = SwitchStatement(ctrl, Body(False, []), SwitchIndex(_DummyCtx(), None))  # type: ignore[arg-type]
        self.assertIn("switch ((s32)(arg2))", sw.format(fmt))


if __name__ == "__main__":
    unittest.main()
