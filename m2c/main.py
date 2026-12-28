from __future__ import annotations
import argparse
import contextlib
from dataclasses import dataclass
import gc
import io
import re
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

from .c_types import build_typemap, dump_typemap
from .compiler_detect import detect_mips_compiler
from .error import DecompFailure
from .flow_graph import FlowGraph, build_flowgraph
from .if_statements import get_function_text
from .options import CodingStyle, Options, Target
from .asm_file import AsmData, Function, parse_file
from .instruction import InstrProcessingFailure
from .translate import (
    Arch,
    FunctionInfo,
    GlobalInfo,
    translate_to_ast,
    narrow_func_call_outputs,
    visualize_flowgraph,
)
from .types import TypePool
from .arch_arm import ArmArch, ArmGbaArch
from .arch_mips import MipsArch, MipseeArch
from .arch_ppc import PpcArch
from .arch_sh import Sh2Arch, Sh4Arch


@dataclass
class DecompilationState:
    @dataclass
    class Valid:
        flow_graph: FlowGraph
        info: Optional[FunctionInfo] = None

    function: Function
    state: Union[Valid, Exception]


@dataclass
class BrowserResult:
    returncode: int
    output: str


def decompile_for_browser(source: str, context: str, flags: List[str]) -> BrowserResult:
    stdout = io.StringIO()
    stderr = io.StringIO()

    with tempfile.TemporaryDirectory(prefix="m2c-browser-") as tmpdir:
        base_path = Path(tmpdir)
        asm_path = base_path / "input.s"
        asm_path.write_text(source, encoding="utf-8")

        argv = flags + ["--no-cache", "--visualize-format=dot"]
        context_path = base_path / "context.c"
        context_path.write_text(context, encoding="utf-8")
        argv.extend(["--context", str(context_path)])
        argv.append(str(asm_path))

        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            options = parse_flags(argv)
            returncode = run(options)

    err = stderr.getvalue()
    if err and (options.visualize_flowgraph is None or returncode != 0):
        stdout.write(err)
    return BrowserResult(returncode, stdout.getvalue())


def print_exception(exc: Exception, sanitize: bool) -> None:
    """Print a traceback for the current exception to stdout.

    If `sanitize` is true, the filename's full path is stripped,
    and the line is set to 0. These changes make the test output
    less brittle."""
    if sanitize:
        tb = traceback.TracebackException(type(exc), exc, exc.__traceback__)
        if tb.exc_type == InstrProcessingFailure and tb.__cause__:
            tb = tb.__cause__
        for frame in tb.stack:
            frame.lineno = 0
            frame.end_lineno = 0
            frame.filename = Path(frame.filename).name
        for line in tb.format(chain=False):
            print(line, end="")
    else:
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stdout)


def print_exception_as_comment(
    exc: Exception, options: Options, context: Optional[str]
) -> None:
    context_phrase = f" in {context}" if context is not None else ""
    if isinstance(exc, OSError):
        print(f"/* OSError{context_phrase}: {exc} */")
        return
    elif isinstance(exc, DecompFailure):
        print("/*")
        print(f"Decompilation failure{context_phrase}:\n")
        print(exc)
        if options.stacktrace:
            tb = traceback.TracebackException(type(exc), exc, exc.__traceback__)
            tb = tb.__cause__ or tb.__context__
            if tb:
                print()
                for line in tb.format():
                    print(line, end="")
        print("*/")
    else:
        print("/*")
        print(f"Internal error{context_phrase}:\n")
        print_exception(exc, sanitize=options.sanitize_tracebacks)
        print("*/")


def run(options: Options) -> int:
    arch: Arch
    if options.target.arch == Target.ArchEnum.MIPS:
        if options.target.platform == Target.PlatformEnum.MIPSEE:
            arch = MipseeArch()
        else:
            arch = MipsArch()
    elif options.target.arch == Target.ArchEnum.PPC:
        arch = PpcArch()
    elif options.target.arch == Target.ArchEnum.ARM:
        if options.target.platform == Target.PlatformEnum.GBA:
            arch = ArmGbaArch()
        else:
            arch = ArmArch()
    elif options.target.arch == Target.ArchEnum.SH:
        if options.target.platform == Target.PlatformEnum.SH4:
            arch = Sh4Arch()
        else:
            arch = Sh2Arch()
    else:
        raise ValueError(f"Invalid target arch: {options.target.arch}")

    all_functions: Dict[str, Function] = {}
    asm_data = AsmData()
    try:
        for filename in options.filenames:
            if filename == "-":
                asm_file = parse_file(sys.stdin, arch, options)
            else:
                with open(filename, "r", encoding="utf-8-sig") as f:
                    asm_file = parse_file(f, arch, options)
            all_functions.update((fn.name, fn) for fn in asm_file.functions)
            asm_file.asm_data.merge_into(asm_data)

        if options.heuristic_strings:
            asm_data.detect_heuristic_strings()
        typemap = build_typemap(options.c_contexts, arch, use_cache=options.use_cache)
    except Exception as e:
        print_exception_as_comment(e, options, context=None)
        return 1

    if options.dump_typemap:
        dump_typemap(typemap)
        return 0

    if not options.function_indexes_or_names:
        functions = list(all_functions.values())
    else:
        functions_by_c_name = {
            arch.c_symbol_name(name): function
            for name, function in all_functions.items()
        }
        functions = []
        for index_or_name in options.function_indexes_or_names:
            if isinstance(index_or_name, int):
                if not (0 <= index_or_name < len(all_functions)):
                    print(
                        f"Function index {index_or_name} is out of bounds (must be between "
                        f"0 and {len(all_functions) - 1}).",
                        file=sys.stderr,
                    )
                    return 1
                functions.append(list(all_functions.values())[index_or_name])
            else:
                function = all_functions.get(index_or_name)
                if function is None:
                    function = functions_by_c_name.get(index_or_name)
                if function is None:
                    print(f"Function {index_or_name} not found.", file=sys.stderr)
                    return 1
                functions.append(function)

    if options.detect_compiler and options.target.arch == Target.ArchEnum.MIPS:
        det = detect_mips_compiler(functions)
        options.target.compiler = det.compiler
        sig_str = ",".join(det.signals) or "default"
        print(
            f"/* m2c detected compiler: {det.profile} "
            f"(target=mips-{det.compiler.value}-c, confidence={det.confidence}, signals={sig_str}) */"
        )

    fmt = options.formatter()
    function_names = set(all_functions.keys())
    typepool = TypePool(
        unknown_field_prefix="unk_" if fmt.coding_style.unknown_underscore else "unk",
        unk_inference=options.unk_inference,
        union_field_overrides=options.union_field_overrides,
    )
    global_info = GlobalInfo(
        asm_data,
        arch,
        options.target,
        function_names,
        typemap,
        typepool,
        deterministic_vars=options.deterministic_vars,
        stack_spill_detection=options.stack_spill_detection,
    )

    decompilations: List[DecompilationState] = []
    for function in functions:
        state: Union[DecompilationState.Valid, Exception]
        try:
            narrow_func_call_outputs(function, global_info)
            flow_graph = build_flowgraph(
                function,
                global_info.asm_data,
                arch,
                fragment=False,
                print_warnings=options.debug,
                debug_patterns=options.debug_patterns,
            )
            state = DecompilationState.Valid(flow_graph)
        except Exception as e:
            # Store the exception for later, to preserve the order in the output
            state = e
        decompilations.append(DecompilationState(function, state))

    # Perform the preliminary passes to improve type resolution, but discard the results
    global_decls_exc: Optional[Exception] = None
    for i in range(options.passes - 1):
        for decomp in decompilations:
            if isinstance(decomp.state, Exception):
                continue
            flow_graph = decomp.state.flow_graph
            try:
                flow_graph.reset_block_info()
                decomp.state.info = translate_to_ast(
                    decomp.function, flow_graph, options, global_info
                )
            except Exception as e:
                decomp.state = e

        if global_decls_exc is None:
            try:
                global_info.global_decls(fmt, options.global_decls, [])
            except Exception as e:
                global_decls_exc = e

        for decomp in decompilations:
            if isinstance(decomp.state, Exception):
                continue
            info = decomp.state.info
            assert info is not None
            try:
                get_function_text(info, options)
            except Exception as e:
                decomp.state = e

        # This operation can change struct field paths, so it is only performed
        # after discarding all of the translated Expressions.
        typepool.prune_structs()

    for decomp in decompilations:
        if isinstance(decomp.state, Exception):
            continue
        flow_graph = decomp.state.flow_graph
        try:
            flow_graph.reset_block_info()
            decomp.state.info = translate_to_ast(
                decomp.function, flow_graph, options, global_info
            )
        except Exception as e:
            decomp.state = e

    if options.visualize_flowgraph is not None:
        decomp = decompilations[0]
        try:
            if isinstance(decomp.state, Exception):
                raise decomp.state from None
            dot_source = visualize_flowgraph(
                decomp.state.flow_graph, options.visualize_flowgraph
            )
            if options.visualize_format == Options.VisualizeFormatEnum.SVG:
                import graphviz

                svg_bytes: bytes = graphviz.Source(dot_source).pipe("svg")
                sys.stdout.buffer.write(svg_bytes)
            else:
                sys.stdout.write(dot_source)
            return 0
        except Exception as e:
            print_exception_as_comment(e, options, context=None)
            return 1

    return_code = 0
    try:
        type_decls = typepool.format_type_declarations(
            fmt, stack_structs=options.print_stack_structs
        )
        if type_decls:
            print(type_decls)

        if global_decls_exc is not None:
            raise global_decls_exc from None

        infos = [
            d.state.info
            for d in decompilations
            if not isinstance(d.state, Exception) and d.state.info is not None
        ]
        global_decls = global_info.global_decls(fmt, options.global_decls, infos)
        if global_decls:
            print(global_decls)
    except Exception as e:
        print_exception_as_comment(e, options, context=None)
        return_code = 1

    for index, decomp in enumerate(decompilations):
        if index != 0:
            print()
        function = decomp.function
        try:
            if options.print_assembly:
                print(function)
                print()

            if isinstance(decomp.state, Exception):
                raise decomp.state from None

            assert decomp.state.info is not None
            function_text = get_function_text(decomp.state.info, options)
            if options.synth_structs and options.valid_syntax:
                function_text = _synthesize_structs_in_c(function_text, function.name)
            print(function_text)

        except Exception as e:
            print_exception_as_comment(e, options, context=f"function {function.name}")
            return_code = 1

    for warning in typepool.warnings:
        line = fmt.with_comments("", comments=[warning])
        if line:
            print(line)

    return return_code


_M2C_FIELD_RE = re.compile(
    r"M2C_FIELD\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([^,]+?)\s*,\s*(0x[0-9A-Fa-f]+|-?\d+)\s*\)"
)


def _strip_outer_ptr_field_type(
    ptr_type_str: str,
) -> Optional[Tuple[str, int, int, str]]:
    """Map an `M2C_FIELD(..., T *, off)` pointer type to `(c_type_decl_fmt, size, align, kind)`."""
    ts = " ".join(ptr_type_str.split())
    if not ts.endswith("*"):
        return None
    inner = ts[:-1].strip()
    if inner in ("s8", "u8"):
        return (inner, 1, 1, inner)
    if inner == "M2C_UNK8":
        return ("s8", 1, 1, "s8")
    if inner in ("s16", "u16"):
        return (inner, 2, 2, inner)
    if inner == "M2C_UNK16":
        return ("s16", 2, 2, "s16")
    if inner in ("s32", "u32", "f32"):
        return (inner, 4, 4, inner)
    if inner in ("M2C_UNK", "M2C_UNK32"):
        return ("s32", 4, 4, "unk32")
    if inner == "f64":
        return (inner, 8, 8, inner)
    if inner.endswith("*") and "?" not in inner:
        if "M2C_" in inner:
            return ("void *", 4, 4, "ptr")
        return (inner, 4, 4, "ptr")
    return None


def _all_int_field_uses_are_zero_stores(base: str, off: int, stmt_str: str) -> bool:
    """Return True if every s32/u32 M2C_FIELD store at `(base, off)` writes literal 0."""
    off_alts = f"(?:0x{off:X}|0x{off:x}|{off})"
    pat = re.compile(
        rf"M2C_FIELD\(\s*{re.escape(base)}\s*,\s*(?:s32|u32|s64|u64)\s*\*\s*,\s*{off_alts}\s*\)"
    )
    found = False
    for m in pat.finditer(stmt_str):
        found = True
        after = stmt_str[m.end() : m.end() + 24]
        if not re.match(r"^\s*=\s*(?:0|0x0)[Uu]?\s*;", after):
            return False
    return found


def _merge_synth_field_type(
    old_t: Tuple[str, int, int, str],
    new_t: Tuple[str, int, int, str],
    base: str,
    off: int,
    stmt_str: str,
) -> Optional[Tuple[str, int, int, str]]:
    if old_t == new_t:
        return old_t
    if old_t[1] != new_t[1]:
        return None
    if old_t[3] == "unk32":
        return new_t
    if new_t[3] == "unk32":
        return old_t
    if old_t[3] in ("f32", "f64") and new_t[3] in ("s32", "u32", "s64", "u64"):
        return (
            old_t if _all_int_field_uses_are_zero_stores(base, off, stmt_str) else None
        )
    if new_t[3] in ("f32", "f64") and old_t[3] in ("s32", "u32", "s64", "u64"):
        return (
            new_t if _all_int_field_uses_are_zero_stores(base, off, stmt_str) else None
        )
    if "f" in old_t[3] or "f" in new_t[3]:
        return None
    if new_t[3] == "ptr":
        return new_t
    return old_t


_DECL_TYPE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:struct|union|enum)\s+[A-Za-z_]\w*|void|s8|u8|s16|u16|s32|u32|s64|u64|f32|f64|M2C_UNK\w*|unsigned\s+\w+|signed\s+\w+)\s*(?:\*+\s*|\s+)[A-Za-z_]\w*(?:\s*\[\s*(?:0x[0-9A-Fa-f]+|\d+)\s*\])?\s*(?:/\*.*?\*/\s*)?;\s*$"
)
_C_TYPE_CAST_RE = re.compile(
    r"^(?:(?:struct|union|enum)\s+[A-Za-z_]\w*|void|unsigned(?:\s+\w+)?|signed(?:\s+\w+)?|s8|u8|s16|u16|s32|u32|s64|u64|f32|f64|M2C_UNK\w*)(?:\s*\*+)?$"
)


def _split_body_decls_stmts(body_str: str) -> Tuple[str, str]:
    lines = body_str.splitlines()
    split_i = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or _DECL_TYPE_PREFIX_RE.match(s):
            split_i = i + 1
        else:
            break
    return "\n".join(lines[:split_i]), "\n".join(lines[split_i:])


def _find_unary_deref_spans(text: str, base: str) -> List[Tuple[int, int]]:
    pat = re.compile(
        rf"\*\s*(?:\(\s*\b{re.escape(base)}\b\s*\)|\b{re.escape(base)}\b(?!\s*\())"
    )
    spans: List[Tuple[int, int]] = []
    for m in pat.finditer(text):
        start = m.start()
        j = start - 1
        while j >= 0 and text[j] in " \t":
            j -= 1
        if j < 0:
            spans.append((start, m.end()))
            continue
        ch = text[j]
        if ch == ")":
            depth = 1
            k = j - 1
            while k >= 0 and depth > 0:
                if text[k] == ")":
                    depth += 1
                elif text[k] == "(":
                    depth -= 1
                k -= 1
            if depth == 0:
                inside = " ".join(text[k + 2 : j].split())
                if _C_TYPE_CAST_RE.match(inside):
                    spans.append((start, m.end()))
            continue
        if ch.isalnum() or ch == "_":
            k = j
            while k >= 0 and (text[k].isalnum() or text[k] == "_"):
                k -= 1
            tok = text[k + 1 : j + 1]
            if tok in ("return", "case", "else"):
                spans.append((start, m.end()))
            continue
        if ch not in "]\n\r" and ch in "([,;=!~?:+-&|^<>*/%@{\\":
            spans.append((start, m.end()))
        elif ch in "\n\r{":
            spans.append((start, m.end()))
    return spans


_CONST_PTR_BASE_ADD_RE = re.compile(
    r"\b([A-Za-z_]\w*)\b[ \t]*\+(?!=)[ \t]*(0x[0-9A-Fa-f]+|\d+)\b"
)


def _has_disallowed_ptr_arith(stmt_no_fields: str, base: str) -> bool:
    """Return True if `base` participates in subtraction or non-constant pointer addition."""
    esc = re.escape(base)
    # Disallow binary `other op base` (must have spaces around -/*/% so unary `*base` never matches)
    if re.search(rf"(?:[ \t][+\-*/%][ \t]|<<|>>)[ \t]*\b{esc}\b", stmt_no_fields):
        return True
    # Disallow `base - ...` (negative offset / pointer diff)
    if re.search(rf"\b{esc}\b[ \t]*-(?!=)[ \t]*[^\s=]", stmt_no_fields):
        return True
    # Check every `base + rhs`: allow ONLY pure integer literal `0x...` / digits
    for m in re.finditer(
        rf"\b{esc}\b[ \t]*\+(?!=)[ \t]*([^\s,;)\]+*/%&|^<>!=]+|\()", stmt_no_fields
    ):
        rhs = m.group(1)
        if not re.match(r"^(?:0x[0-9A-Fa-f]+|\d+)$", rhs):
            return True
    return False


def _rewrite_outside_m2c_fields(stmt_str: str, fn: Callable[[str], str]) -> str:
    mf_ranges = [(mm.start(), mm.end()) for mm in _M2C_FIELD_RE.finditer(stmt_str)]
    seg_start = 0
    parts: List[str] = []
    for ms, me in mf_ranges + [(len(stmt_str), len(stmt_str))]:
        chunk = stmt_str[seg_start:ms]
        parts.append(fn(chunk))
        if ms < me:
            parts.append(stmt_str[ms:me])
        seg_start = me
    return "".join(parts)


def _iter_m2c_field_calls(stmt_str: str) -> List[Tuple[int, int, str, str, int]]:
    """Return `(start, end, base_expr, ptr_type, off_int)` for every balanced `M2C_FIELD(...)` call."""
    out: List[Tuple[int, int, str, str, int]] = []
    pos = 0
    needle = "M2C_FIELD("
    n = len(stmt_str)
    while True:
        idx = stmt_str.find(needle, pos)
        if idx == -1:
            break
        start_args = idx + len(needle)
        depth = 0
        commas: List[int] = []
        end_pos = -1
        for p in range(start_args, n):
            ch = stmt_str[p]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    end_pos = p
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                commas.append(p)
        if end_pos == -1 or len(commas) != 2:
            pos = start_args
            continue
        base_s = stmt_str[start_args : commas[0]].strip()
        ptype_s = stmt_str[commas[0] + 1 : commas[1]].strip()
        off_s = stmt_str[commas[1] + 1 : end_pos].strip()
        if re.fullmatch(r"0x[0-9A-Fa-f]+|-?\d+", off_s):
            out.append((idx, end_pos + 1, base_s, ptype_s, int(off_s, 0)))
        pos = start_args
    return out


def _strip_matching_parens(expr_s: str) -> str:
    s = expr_s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_whole = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched_whole = False
                    break
        if matched_whole and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _strip_leading_ptr_cast(expr_s: str) -> str:
    s = _strip_matching_parens(expr_s)
    while s.startswith("("):
        depth = 0
        end_cast = -1
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_cast = i
                    break
        if end_cast == -1:
            break
        inside = " ".join(s[1:end_cast].split())
        if _C_TYPE_CAST_RE.match(inside) and "*" in inside:
            rest = s[end_cast + 1 :].strip()
            if rest:
                s = _strip_matching_parens(rest)
                continue
        break
    return s


def _split_top_level_binop(expr_s: str, token: str) -> Optional[Tuple[str, str]]:
    """Split on the rightmost top-level `token` (`' + '` or `' * '`), respecting `()` and `[]`."""
    depth = 0
    tlen = len(token)
    for i in range(len(expr_s) - 1, -1, -1):
        ch = expr_s[i]
        if ch in (")", "]"):
            depth += 1
        elif ch in ("(", "["):
            depth -= 1
        elif depth == 0 and i <= len(expr_s) - tlen and expr_s[i : i + tlen] == token:
            return expr_s[:i].strip(), expr_s[i + tlen :].strip()
    return None


def _collect_single_def_strides(stmt_str: str) -> Dict[str, Tuple[str, int]]:
    """Collect single-assignment locals of the form `var_s = idx_expr * STRIDE;`."""
    assigns: Dict[str, List[str]] = {}
    for m in re.finditer(
        r"^\s*([A-Za-z_]\w*)\s*=(?!=)\s*([^;\n]+);\s*$", stmt_str, re.M
    ):
        assigns.setdefault(m.group(1), []).append(m.group(2).strip())

    # Reject any stride var mutated in any compound assignment or another assignment
    reassigned: Set[str] = {
        m.group(1)
        for m in re.finditer(
            r"\b([A-Za-z_]\w*)\s*(?:\+=|-=|\*=|/=|<<=|>>=|\+\+|--)", stmt_str
        )
    }
    stride_map: Dict[str, Tuple[str, int]] = {}
    for vname, rhss in assigns.items():
        if len(rhss) != 1 or vname in reassigned:
            continue
        rhs = _strip_matching_parens(rhss[0])
        sp = _split_top_level_binop(rhs, " * ")
        if sp is None:
            continue
        lhs_s, rhs_s = _strip_matching_parens(sp[0]), _strip_matching_parens(sp[1])
        idx_tok: Optional[str] = None
        stride_k: Optional[int] = None
        if re.fullmatch(r"0x[0-9A-Fa-f]+|\d+", rhs_s):
            idx_tok = lhs_s
            stride_k = int(rhs_s, 0)
        elif re.fullmatch(r"0x[0-9A-Fa-f]+|\d+", lhs_s):
            idx_tok = rhs_s
            stride_k = int(lhs_s, 0)
        if (
            idx_tok is not None
            and stride_k is not None
            and 2 <= stride_k <= 0x1000
            and re.fullmatch(r"[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*", idx_tok)
            and idx_tok not in reassigned
            and len(assigns.get(idx_tok.split("->")[0].split(".")[0], [])) <= 1
        ):
            stride_map[vname] = (idx_tok, stride_k)
    return stride_map


def _parse_strided_base_expr(
    base_expr_str: str, stride_vars: Dict[str, Tuple[str, int]]
) -> Optional[Tuple[str, str, int, bool]]:
    """Parse `base + idx * K` (with optional outer Fix-#1 `(T *)((unsigned char *)...)`) -> `(base_tok, idx_expr, stride, had_byte_cast)`."""
    raw_stripped = _strip_matching_parens(base_expr_str)
    had_byte_cast = "unsigned char" in raw_stripped
    unwrapped = _strip_leading_ptr_cast(raw_stripped)
    sp = _split_top_level_binop(unwrapped, " + ")
    if sp is None:
        return None
    part_a, part_b = sp
    for cand_base, cand_off in ((part_a, part_b), (part_b, part_a)):
        clean_base = _strip_leading_ptr_cast(cand_base)
        if not re.fullmatch(
            r"&?[A-Za-z_]\w*(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)*", clean_base
        ):
            continue
        off_u = _strip_matching_parens(cand_off)
        if off_u in stride_vars:
            idx_s, k_val = stride_vars[off_u]
            return (clean_base, idx_s, k_val, had_byte_cast)
        mul_sp = _split_top_level_binop(off_u, " * ")
        if mul_sp is not None:
            ml, mr = _strip_matching_parens(mul_sp[0]), _strip_matching_parens(
                mul_sp[1]
            )
            idx_e: Optional[str] = None
            k_v: Optional[int] = None
            if re.fullmatch(r"0x[0-9A-Fa-f]+|\d+", mr):
                idx_e, k_v = ml, int(mr, 0)
            elif re.fullmatch(r"0x[0-9A-Fa-f]+|\d+", ml):
                idx_e, k_v = mr, int(ml, 0)
            if (
                idx_e is not None
                and k_v is not None
                and 2 <= k_v <= 0x1000
                and "," not in idx_e
                and ";" not in idx_e
            ):
                return (clean_base, idx_e, k_v, had_byte_cast)
    return None


def _synthesize_indexed_struct_arrays_in_c(
    header_str: str,
    decl_str: str,
    stmt_str: str,
    sanitized_fn: str,
    typedefs: List[str],
) -> Tuple[str, str, str]:
    """Promote remaining strided `M2C_FIELD(base + idx * K, T *, off)` accesses into `M2cAutoElem_` array indexing."""
    used_snames: Set[str] = {
        m.group(1) for m in re.finditer(r"\b(M2cAuto\w+)\b", "\n".join(typedefs))
    }
    decl_pat_tmpl = r"(?:(?<=^)|(?<=[\s(,;]))((?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?)\s*\b{base}\b(?=\s*[,);])"

    for _pass in range(2):
        calls = _iter_m2c_field_calls(stmt_str)
        if not calls:
            break
        stride_vars = _collect_single_def_strides(stmt_str)

        # Process innermost M2C_FIELD calls first so nested strided table lookups rewrite cleanly.
        innermost_calls = [
            c
            for c in calls
            if "M2C_FIELD(" not in stmt_str[c[0] + len("M2C_FIELD(") : c[1]]
        ]
        groups: Dict[
            Tuple[str, int],
            List[Tuple[int, int, str, Tuple[str, int, int, str], int, bool]],
        ] = {}
        for cs, ce, base_s, ptype_s, off in innermost_calls:
            parsed_t = _strip_outer_ptr_field_type(ptype_s)
            if parsed_t is None or off < 0:
                continue
            parsed_b = _parse_strided_base_expr(base_s, stride_vars)
            if parsed_b is None:
                continue
            base_tok, idx_expr, stride_b, had_byte_cast = parsed_b
            if off + parsed_t[1] > stride_b:
                continue
            # If bare local/param identifier without & or byte cast, check its element size isn't > 1
            if re.fullmatch(r"[A-Za-z_]\w*", base_tok) and not had_byte_cast:
                dm_b = re.search(
                    decl_pat_tmpl.format(base=re.escape(base_tok)),
                    header_str + "\n" + decl_str,
                    re.M,
                )
                if dm_b is not None:
                    rt_b = " ".join(dm_b.group(1).split())
                    if rt_b in ("s16 *", "u16 *", "s32 *", "u32 *", "f32 *", "f64 *"):
                        continue
            groups.setdefault((base_tok, stride_b), []).append(
                (cs, ce, idx_expr, parsed_t, off, had_byte_cast)
            )

        if not groups:
            break

        replacements: List[Tuple[int, int, str]] = []
        promote_decls: List[Tuple[str, str]] = []
        any_promoted = False

        for (base_tok, stride_b), items in sorted(groups.items()):
            flds: Dict[int, Tuple[str, int, int, str]] = {}
            by_off: Dict[int, List[Tuple[int, int, Tuple[str, int, int, str]]]] = {}
            for cs, ce, _idx, pt, off, _hc in items:
                by_off.setdefault(off, []).append((cs, ce, pt))

            conflict = False
            for off, occs in sorted(by_off.items()):
                cur_t = occs[0][2]
                for cs_o, ce_o, nxt_t in occs[1:]:
                    if cur_t == nxt_t:
                        continue
                    if cur_t[1] != nxt_t[1]:
                        conflict = True
                        break
                    if cur_t[3] == "unk32":
                        cur_t = nxt_t
                    elif nxt_t[3] == "unk32":
                        pass
                    elif cur_t[3] in ("f32", "f64") and nxt_t[3] in (
                        "s32",
                        "u32",
                        "s64",
                        "u64",
                    ):
                        if not all(
                            re.match(
                                r"^\s*=\s*(?:0|0x0)[Uu]?\s*;",
                                stmt_str[ce_x : ce_x + 24],
                            )
                            for _cs_x, ce_x, pt_x in occs
                            if pt_x[3] in ("s32", "u32", "s64", "u64")
                        ):
                            conflict = True
                            break
                    elif nxt_t[3] in ("f32", "f64") and cur_t[3] in (
                        "s32",
                        "u32",
                        "s64",
                        "u64",
                    ):
                        if all(
                            re.match(
                                r"^\s*=\s*(?:0|0x0)[Uu]?\s*;",
                                stmt_str[ce_x : ce_x + 24],
                            )
                            for _cs_x, ce_x, pt_x in occs
                            if pt_x[3] in ("s32", "u32", "s64", "u64")
                        ):
                            cur_t = nxt_t
                        else:
                            conflict = True
                            break
                    elif "f" in cur_t[3] or "f" in nxt_t[3]:
                        conflict = True
                        break
                    elif nxt_t[3] == "ptr":
                        cur_t = nxt_t
                if conflict:
                    break
                flds[off] = cur_t
            if conflict or not flds:
                continue

            sorted_offs = sorted(flds.items())
            cur = 0
            struct_lines: List[str] = []
            valid_layout = True
            max_align = 1
            pad_idx = 0
            for off, (cdecl, fsz, falign, _) in sorted_offs:
                if off < cur or (off % falign) != 0:
                    valid_layout = False
                    break
                max_align = max(max_align, falign)
                if cur < off:
                    struct_lines.append(f"    u8 pad_{pad_idx:X}[0x{off - cur:X}];")
                    pad_idx += 1
                    cur = off
                if cdecl.endswith("*"):
                    struct_lines.append(f"    {cdecl}f_0x{off:X};")
                else:
                    struct_lines.append(f"    {cdecl} f_0x{off:X};")
                cur += fsz
            if not valid_layout or cur > stride_b or (stride_b % max_align) != 0:
                continue
            if cur < stride_b:
                struct_lines.append(f"    u8 pad_end[0x{stride_b - cur:X}];")
                cur = stride_b

            sim_off = 0
            for off, (_, fsz, falign, _) in sorted_offs:
                if sim_off < off:
                    sim_off = off
                sim_off = (sim_off + falign - 1) & ~(falign - 1)
                if sim_off != off:
                    valid_layout = False
                    break
                sim_off += fsz
            if not valid_layout:
                continue

            clean_base = re.sub(r"[^A-Za-z0-9_]+", "_", base_tok.lstrip("&")).strip("_")
            sname = f"M2cAutoElem_{sanitized_fn}_{clean_base}"
            if sname in used_snames:
                sname = f"{sname}_s{stride_b:X}"
            if sname in used_snames:
                continue
            used_snames.add(sname)
            typedefs.append(
                "typedef struct "
                + sname
                + " {\n"
                + "\n".join(struct_lines)
                + "\n} "
                + sname
                + ";\n"
            )
            any_promoted = True

            can_retype_var = False
            if re.fullmatch(r"[A-Za-z_]\w*", base_tok):
                decl_pat = re.compile(
                    decl_pat_tmpl.format(base=re.escape(base_tok)), re.M
                )
                dm = decl_pat.search(header_str) or decl_pat.search(decl_str)
                if dm is not None:
                    raw_decl_t = " ".join(dm.group(1).split())
                    if raw_decl_t in (
                        "void *",
                        "M2C_UNK *",
                        "M2C_UNK32 *",
                        "M2C_UNK",
                        "s8 *",
                        "u8 *",
                        "s32",
                        "u32",
                    ):
                        # Check outside matched spans for any other uses of base_tok
                        masked = list(stmt_str)
                        for cs, ce, *_ in items:
                            for k in range(cs, ce):
                                masked[k] = " "
                        outside = "".join(masked)
                        if not re.search(rf"\b{re.escape(base_tok)}\b", outside):
                            can_retype_var = True

            if can_retype_var:
                promote_decls.append((base_tok, sname))

            for cs, ce, idx_expr, _pt, off, _hc in items:
                if can_retype_var:
                    repl_s = f"{base_tok}[{idx_expr}].f_0x{off:X}"
                else:
                    repl_s = f"(({sname} *){base_tok})[{idx_expr}].f_0x{off:X}"
                replacements.append((cs, ce, repl_s))

        if not any_promoted or not replacements:
            break

        # Verify spans are mutually disjoint before splicing right-to-left
        replacements.sort(key=lambda x: x[0])
        disjoint: List[Tuple[int, int, str]] = []
        last_end = -1
        for cs, ce, r_s in replacements:
            if cs >= last_end:
                disjoint.append((cs, ce, r_s))
                last_end = ce
        for cs, ce, r_s in reversed(disjoint):
            stmt_str = stmt_str[:cs] + r_s + stmt_str[ce:]

        for base_tok, sname in promote_decls:
            header_str = re.sub(
                rf"(?:(?<=^)|(?<=[\s(,;]))(?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?\s*\b{re.escape(base_tok)}\b(?=\s*[,);])",
                f"{sname} *{base_tok}",
                header_str,
            )
            decl_str = re.sub(
                rf"^(\s*)(?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?\s*\b{re.escape(base_tok)}\s*;",
                rf"\1{sname} *{base_tok};",
                decl_str,
                flags=re.M,
            )

    return header_str, decl_str, stmt_str


def _synthesize_stack_clusters_in_c(
    header_str: str, decl_str: str, stmt_str: str
) -> Tuple[str, str]:
    """Group contiguous 4-byte stack scalars `sp{X}, sp{X+4}, sp{X+8}[, sp{X+C}]` when `&sp{X}` is passed to calls."""
    if "&sp" not in stmt_str or not decl_str:
        return decl_str, stmt_str
    decl_lines = decl_str.splitlines()
    sp_decl_re = re.compile(
        r"^([ \t]*)(f32|s32|u32|M2C_UNK32)[ \t]+sp([0-9A-Fa-f]+)\s*;\s*$"
    )
    any_sp_re = re.compile(r"^[ \t]*\S+(?:\s*\*+)?[ \t]+sp([0-9A-Fa-f]+)\b")
    sp_by_off: Dict[int, Tuple[int, str, str, str]] = {}
    all_sp_offs: Set[int] = set()
    for idx, ln in enumerate(decl_lines):
        ma = any_sp_re.match(ln)
        if ma:
            all_sp_offs.add(int(ma.group(1), 16))
        ms = sp_decl_re.match(ln)
        if ms:
            off = int(ms.group(3), 16)
            sp_by_off[off] = (idx, ms.group(1), ms.group(2), ms.group(3))

    call_addr_offs = {
        int(m.group(1), 16)
        for m in re.finditer(r"(?<=[(, \t])&sp([0-9A-Fa-f]+)\b", stmt_str)
    }
    if not call_addr_offs or not sp_by_off:
        return decl_str, stmt_str

    consumed_offs: Set[int] = set()
    lines_to_drop: Set[int] = set()
    new_decl_lines = list(decl_lines)
    cur_stmt = stmt_str

    for off0 in sorted(call_addr_offs):
        if off0 in consumed_offs or off0 not in sp_by_off:
            continue
        idx0, indent0, ty0, hex0 = sp_by_off[off0]
        # Verify 3 or 4 contiguous 4-byte scalars with identical type and no overlapping intermediate offsets
        count = 0
        for step in range(4):
            off_k = off0 + 4 * step
            if any(
                (off0 + 4 * (step - 1) < o < off_k) for o in all_sp_offs if step > 0
            ):
                break
            if (
                off_k in consumed_offs
                or off_k not in sp_by_off
                or sp_by_off[off_k][2] != ty0
            ):
                break
            if step > 0 and re.search(
                rf"&sp{re.escape(sp_by_off[off_k][3])}\b", cur_stmt
            ):
                break
            count = step + 1
        if count < 3:
            continue

        group_offs = [off0 + 4 * k for k in range(count)]
        consumed_offs.update(group_offs)
        new_decl_lines[idx0] = f"{indent0}{ty0} sp{hex0}[{count}];"
        for off_k in group_offs[1:]:
            lines_to_drop.add(sp_by_off[off_k][0])

        # Mark `&sp{hex0}` with temporary sentinel so bare `sp{hex0}` -> `sp{hex0}[0]` does not clobber decay
        sentinel = f"__M2C_SP_ADDR_{hex0}__"
        cur_stmt = re.sub(rf"&sp{re.escape(hex0)}\b", sentinel, cur_stmt)
        for k, off_k in enumerate(group_offs):
            hex_k = sp_by_off[off_k][3]
            cur_stmt = re.sub(rf"\bsp{re.escape(hex_k)}\b", f"sp{hex0}[{k}]", cur_stmt)
        cur_stmt = cur_stmt.replace(sentinel, f"sp{hex0}")

    if not lines_to_drop and len(new_decl_lines) == len(decl_lines):
        return decl_str, stmt_str
    kept_decls = [ln for i, ln in enumerate(new_decl_lines) if i not in lines_to_drop]
    return "\n".join(kept_decls), cur_stmt


def _synthesize_structs_in_c(fn_text: str, fn_name: str) -> str:
    """Promote simple `M2C_FIELD(base, T *, off)` (plus `*base` at +0) clusters into C typedef structs."""
    lines = fn_text.splitlines()
    brace_idx = next((i for i, l in enumerate(lines) if "{" in l), None)
    if brace_idx is None:
        return fn_text

    header_str = "\n".join(lines[: brace_idx + 1])
    decl_str, stmt_str = _split_body_decls_stmts("\n".join(lines[brace_idx + 1 :]))
    typedefs: List[str] = []
    sanitized_fn = re.sub(r"[^A-Za-z0-9_]", "_", fn_name)
    promoted_bases: Set[str] = set()

    for _pass in range(2):
        if "M2C_FIELD(" not in stmt_str:
            break

        accesses: Dict[str, Dict[int, Tuple[str, int, int, str]]] = {}
        conflict_bases: Set[str] = set()
        for m in _M2C_FIELD_RE.finditer(stmt_str):
            base, ptype, off_s = m.group(1), m.group(2), m.group(3)
            off = int(off_s, 0)
            if off < 0:
                conflict_bases.add(base)
                continue
            parsed_t = _strip_outer_ptr_field_type(ptype)
            if parsed_t is None:
                conflict_bases.add(base)
                continue
            bmap = accesses.setdefault(base, {})
            if off in bmap:
                merged_t = _merge_synth_field_type(
                    bmap[off], parsed_t, base, off, stmt_str
                )
                if merged_t is None:
                    conflict_bases.add(base)
                else:
                    bmap[off] = merged_t
            else:
                bmap[off] = parsed_t

        if not accesses:
            break

        added_this_pass = False
        decl_pat_tmpl = r"(?:(?<=^)|(?<=[\s(,;]))((?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?)\s*\b{base}\b(?=\s*[,);])"
        for base, flds in sorted(accesses.items()):
            if base in conflict_bases or base in promoted_bases:
                continue
            decl_pat = re.compile(decl_pat_tmpl.format(base=re.escape(base)), re.M)
            dm = decl_pat.search(header_str) or decl_pat.search(decl_str)
            if not dm:
                continue
            raw_decl_t = " ".join(dm.group(1).split())
            if raw_decl_t in (
                "void *",
                "M2C_UNK *",
                "M2C_UNK32 *",
                "M2C_UNK",
                "s8 *",
                "u8 *",
                "s32",
                "u32",
            ):
                elem_sz = 1
            elif raw_decl_t in ("s16 *", "u16 *"):
                elem_sz = 2
            elif raw_decl_t in ("s32 *", "u32 *", "f32 *"):
                elem_sz = 4
            elif raw_decl_t == "f64 *":
                elem_sz = 8
            else:
                continue

            stmt_no_fields = _M2C_FIELD_RE.sub("", stmt_str)
            unary_spans = _find_unary_deref_spans(stmt_no_fields, base)
            if unary_spans:
                parsed_0 = _strip_outer_ptr_field_type(raw_decl_t)
                if parsed_0 is None or raw_decl_t in (
                    "void *",
                    "M2C_UNK *",
                    "M2C_UNK32 *",
                    "M2C_UNK",
                ):
                    continue
                if 0 in flds:
                    merged_0 = _merge_synth_field_type(
                        flds[0], parsed_0, base, 0, stmt_str
                    )
                    if merged_0 is None:
                        continue
                    flds[0] = merged_0
                else:
                    flds[0] = parsed_0

            if re.search(
                rf"\b{re.escape(base)}\s*(?:\[|<<|>>|\*|/|%|&|\^|\|)", stmt_no_fields
            ):
                continue

            stride_bytes: Optional[int] = None
            stride_pats_0 = re.findall(
                rf"\b{re.escape(base)}\s*\+=\s*(0x[0-9A-Fa-f]+|\d+)\s*;", stmt_str
            )
            stride_pats_1 = re.findall(
                rf"\b{re.escape(base)}\s*=\s*\([^)]+\)\s*\(\(\s*unsigned char\s*\*\s*\)\s*{re.escape(base)}\s*\+\s*(0x[0-9A-Fa-f]+|\d+)\s*\)\s*;",
                stmt_str,
            )
            strides_found = [int(x, 0) * elem_sz for x in stride_pats_0] + [
                int(x, 0) for x in stride_pats_1
            ]
            if len(set(strides_found)) == 1:
                stride_bytes = strides_found[0]
            elif len(set(strides_found)) > 1:
                continue

            if _has_disallowed_ptr_arith(stmt_no_fields, base):
                continue

            if len(flds) < 2 and stride_bytes is None:
                continue

            sorted_offs = sorted(flds.items())
            cur = 0
            struct_lines = []
            valid_layout = True
            max_align = 1
            pad_idx = 0
            for off, (cdecl, fsz, falign, _) in sorted_offs:
                if off < cur or (off % falign) != 0:
                    valid_layout = False
                    break
                max_align = max(max_align, falign)
                if cur < off:
                    struct_lines.append(f"    u8 pad_{pad_idx:X}[0x{off - cur:X}];")
                    pad_idx += 1
                    cur = off
                if cdecl.endswith("*"):
                    struct_lines.append(f"    {cdecl}f_0x{off:X};")
                else:
                    struct_lines.append(f"    {cdecl} f_0x{off:X};")
                cur += fsz

            if not valid_layout:
                continue

            padded_end = (cur + max_align - 1) & ~(max_align - 1)
            if stride_bytes is not None:
                if stride_bytes < padded_end or (stride_bytes % max_align) != 0:
                    continue
                if stride_bytes > cur:
                    struct_lines.append(f"    u8 pad_end[0x{stride_bytes - cur:X}];")
                    cur = stride_bytes

            sim_off = 0
            for off, (_, fsz, falign, _) in sorted_offs:
                if sim_off < off:
                    sim_off = off
                sim_off = (sim_off + falign - 1) & ~(falign - 1)
                if sim_off != off:
                    valid_layout = False
                    break
                sim_off += fsz
            if not valid_layout:
                continue

            sname = f"M2cAutoStruct_{sanitized_fn}_{base}"
            typedefs.append(
                "typedef struct "
                + sname
                + " {\n"
                + "\n".join(struct_lines)
                + "\n} "
                + sname
                + ";\n"
            )
            promoted_bases.add(base)
            added_this_pass = True

            header_str = re.sub(
                rf"(?:(?<=^)|(?<=[\s(,;]))(?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?\s*\b{re.escape(base)}\b(?=\s*[,);])",
                f"{sname} *{base}",
                header_str,
            )
            decl_str = re.sub(
                rf"^(\s*)(?:void|s32|u32|s16|u16|s8|u8|f32|f64|M2C_UNK\w*)\s*\*?\s*\b{re.escape(base)}\s*;",
                rf"\1{sname} *{base};",
                decl_str,
                flags=re.M,
            )

            # Rewrite M2C_FIELD(base, ..., off) -> base->f_0xOFF
            def _repl_field(fm: re.Match[str], cur_base: str = base) -> str:
                if fm.group(1) != cur_base:
                    return fm.group(0)
                ov = int(fm.group(3), 0)
                return f"{cur_base}->f_0x{ov:X}"

            stmt_str = _M2C_FIELD_RE.sub(_repl_field, stmt_str)

            # Rewrite unary *base / *(base) outside remaining M2C_FIELD(...) arguments -> base->f_0x0
            if unary_spans:

                def _repl_unary_chunk(chunk: str) -> str:
                    c_spans = _find_unary_deref_spans(chunk, base)
                    if not c_spans:
                        return chunk
                    rebuilt: List[str] = []
                    p0 = 0
                    for us, ue in c_spans:
                        rebuilt.append(chunk[p0:us])
                        rebuilt.append(f"{base}->f_0x0")
                        p0 = ue
                    rebuilt.append(chunk[p0:])
                    return "".join(rebuilt)

                stmt_str = _rewrite_outside_m2c_fields(stmt_str, _repl_unary_chunk)

            # Rewrite constant-offset `base + 0xOFF` -> `(&base->f_0xOFF)` or `((u8 *) base + 0xOFF)`
            add_pat = re.compile(
                rf"\b{re.escape(base)}\b[ \t]*\+(?!=)[ \t]*(0x[0-9A-Fa-f]+|\d+)\b"
            )

            def _repl_add_chunk(chunk: str) -> str:
                def _sub_add(am: re.Match[str]) -> str:
                    ov = int(am.group(1), 0) * elem_sz
                    if ov in flds:
                        return f"(&{base}->f_0x{ov:X})"
                    return f"((u8 *) {base} + 0x{ov:X})"

                return add_pat.sub(_sub_add, chunk)

            stmt_str = _rewrite_outside_m2c_fields(stmt_str, _repl_add_chunk)

            if stride_bytes is not None:
                stmt_str = re.sub(
                    rf"\b{re.escape(base)}\s*\+=\s*(?:0x[0-9A-Fa-f]+|\d+)\s*;",
                    f"{base} += 1;",
                    stmt_str,
                )
                stmt_str = re.sub(
                    rf"\b{re.escape(base)}\s*=\s*\([^)]+\)\s*\(\(\s*unsigned char\s*\*\s*\)\s*{re.escape(base)}\s*\+\s*(?:0x[0-9A-Fa-f]+|\d+)\s*\)\s*;",
                    f"{base} += 1;",
                    stmt_str,
                )

        if not added_this_pass:
            break

    header_str, decl_str, stmt_str = _synthesize_indexed_struct_arrays_in_c(
        header_str, decl_str, stmt_str, sanitized_fn, typedefs
    )
    new_decl_str, new_stmt_str = _synthesize_stack_clusters_in_c(
        header_str, decl_str, stmt_str
    )
    if not typedefs and new_decl_str == decl_str and new_stmt_str == stmt_str:
        return fn_text
    body_out = (new_decl_str + "\n" + new_stmt_str) if new_decl_str else new_stmt_str
    return (
        ("\n".join(typedefs) + "\n" if typedefs else "") + header_str + "\n" + body_out
    )


def parse_flags(flags: List[str]) -> Options:
    parser = argparse.ArgumentParser(
        description="Decompile assembly to C.",
        usage="%(prog)s [-t mips-ido-c] [--context C_FILE] [-f FN ...] filename [filename ...]",
    )

    group = parser.add_argument_group("Input Options")
    group.add_argument(
        metavar="filename",
        nargs="+",
        dest="filenames",
        help="Input asm filename(s)",
    )
    group.add_argument(
        "--context",
        metavar="C_FILE",
        dest="c_contexts",
        action="append",
        type=Path,
        default=[],
        help="Read variable types/function signatures/structs from an existing C file. "
        "The file must already have been processed by the C preprocessor.",
    )
    group.add_argument(
        "--no-cache",
        action="store_false",
        dest="use_cache",
        help="Disable caching of variable types/function signatures/structs from the parsed C context. "
        "This option should be used for untrusted environments. "
        'The cache for "foo/ctx_bar.c" is stored in "foo/ctx_bar.c.m2c". '
        "The *.m2c files automatically regenerate when the source file change, and can be ignored.",
    )
    group.add_argument(
        "-D",
        metavar="SYM[=VALUE]",
        dest="defined",
        action="append",
        default=[],
        help="Mark preprocessor symbol as defined",
    )
    group.add_argument(
        "-U",
        metavar="SYM",
        dest="undefined",
        action="append",
        default=[],
        help="Mark preprocessor symbol as undefined",
    )
    group.add_argument(
        "--incbin-dir",
        dest="incbin_dirs",
        action="append",
        default=[],
        type=Path,
        help="Add search path for loading .incbin directives in the input asm",
    )

    group = parser.add_argument_group("Output Options")
    group.add_argument(
        "-f",
        "--function",
        metavar="FN",
        dest="functions",
        action="append",
        default=[],
        help="Function index or name to decompile",
    )
    group.add_argument(
        "--globals",
        dest="global_decls",
        type=Options.GlobalDeclsEnum,
        choices=list(Options.GlobalDeclsEnum),
        default="used",
        help="Control which global declarations & initializers are emitted. "
        '"all" includes all globals with entries in .data/.rodata/.bss, as well as inferred symbols. '
        '"used" only includes symbols used by the decompiled functions that are not in the context (default). '
        '"none" does not emit any global declarations. ',
    )
    group.add_argument(
        "--stack-structs",
        dest="print_stack_structs",
        action="store_true",
        help=(
            "Include template structs for each function's stack. These can be modified and passed back "
            "into m2c with --context to set the types & names of stack vars."
        ),
    )
    group.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help="Print debug info inline",
    )
    group.add_argument(
        "--debug-patterns",
        dest="debug_patterns",
        action="store_true",
        help="Dump assembly after each matched asm pattern",
    )
    group.add_argument(
        "--stacktrace",
        dest="stacktrace",
        action="store_true",
        help="Print internal stack traces for errors",
    )
    group.add_argument(
        "--print-assembly",
        dest="print_assembly",
        action="store_true",
        help="Print assembly of function to decompile",
    )
    group.add_argument(
        "--dump-typemap",
        dest="dump_typemap",
        action="store_true",
        help="Dump information about all functions and structs from the provided C "
        "context. Mainly useful for debugging.",
    )
    group.add_argument(
        "--visualize",
        dest="visualize_flowgraph",
        nargs="?",
        default=None,
        const=Options.VisualizeTypeEnum.C,
        type=Options.VisualizeTypeEnum,
        choices=list(Options.VisualizeTypeEnum),
        help="Print an SVG visualization of the control flow graph using graphviz",
    )
    group.add_argument(
        "--visualize-format",
        dest="visualize_format",
        default=Options.VisualizeFormatEnum.SVG,
        type=Options.VisualizeFormatEnum,
        choices=list(Options.VisualizeFormatEnum),
        help="Visualization output format (default: %(default)s)",
    )
    group.add_argument(
        "--sanitize-tracebacks",
        dest="sanitize_tracebacks",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    group = parser.add_argument_group("Formatting Options")
    group.add_argument(
        "--valid-syntax",
        dest="valid_syntax",
        action="store_true",
        help="Emit valid C syntax, using macros to indicate unknown types or other "
        "unusual statements. Macro definitions are in `m2c_macros.h`.",
    )
    brace_style = group.add_mutually_exclusive_group()
    brace_style.add_argument(
        "--allman",
        dest="allman",
        action="store_true",
        help="Put braces on separate lines",
    )
    brace_style.add_argument(
        "--knr",
        dest="knr",
        action="store_true",
        help="Put function opening braces on separate lines",
    )
    group.add_argument(
        "--indent-switch-contents",
        dest="indent_switch_contents",
        action="store_true",
        help="Indent switch statements' contents an extra level",
    )
    group.add_argument(
        "--pointer-style",
        dest="pointer_style",
        help="Control whether to output pointer asterisks next to the type name (left) "
        "or next to the variable name (right). Default: right",
        choices=["left", "right"],
        default="right",
    )
    group.add_argument(
        "--unk-underscore",
        dest="unknown_underscore",
        help="Emit unk_X instead of unkX for unknown struct accesses",
        action="store_true",
    )
    group.add_argument(
        "--hex-case",
        dest="hex_case",
        help="Display case labels in hex rather than decimal",
        action="store_true",
    )
    group.add_argument(
        "--comment-style",
        dest="comment_style",
        type=CodingStyle.CommentStyle,
        choices=list(CodingStyle.CommentStyle),
        default="multiline",
        help=(
            "Comment formatting. "
            '"multiline" for C-style `/* ... */`, '
            '"oneline" for C++-style `// ...`, '
            '"none" to disable comments. '
            "Default: multiline"
        ),
    )
    group.add_argument(
        "--comment-column",
        dest="comment_column",
        metavar="N",
        type=int,
        default=52,
        help="Column number to justify comments to. Set to 0 to disable justification. Default: 52",
    )
    group.add_argument(
        "--no-casts",
        dest="skip_casts",
        action="store_true",
        help="Don't emit any type casts",
    )
    group.add_argument(
        "--zfill-constants",
        dest="zfill_constants",
        action="store_true",
        help="Pad hex constants with 0's to fill their type's width.",
    )
    group.add_argument(
        "--force-decimal",
        dest="force_decimal",
        action="store_true",
        help="Force decimal values",
    )
    group.add_argument(
        "--deterministic-vars",
        dest="deterministic_vars",
        action="store_true",
        help="Name temp and phi vars after their location in the source asm, "
        "rather than using an incrementing suffix. Can help reduce diff size in tests.",
    )
    group.add_argument(
        "--descending-regs",
        dest="descending_regs",
        action="store_true",
        help="Sort variables in descending order by register number",
    )
    group.add_argument(
        "--backwards-bss",
        dest="backwards_bss",
        action="store_true",
        help="Sort bss variables backwards compared to what's in the asm",
    )

    group = parser.add_argument_group("Analysis Options")
    group.add_argument(
        "-t",
        "--target",
        dest="target",
        type=Target.parse,
        default="mips-ido-c",
        help="Target platform, compiler, and language triple. "
        "Only platform needs to be provided. "
        "Supported platforms: [mips, mipsel, mipsee, ppc, arm, gba, sh2]. "
        "Supported compilers: [ido, gcc, mwcc] "
        "Supported languages: [c, c++]. "
        "Defaults to mips-ido-c. "
        "If compiler is not provided, it defaults to ido for mips, mwcc for ppc, otherwise gcc. "
        "If language is not provided, it defaults to c++ for mwcc, otherwise c.",
    )
    group.add_argument(
        "--detect-compiler",
        dest="detect_compiler",
        action="store_true",
        default=False,
        help="Automatically fingerprint the MIPS compiler family (gcc295, ido53, kmc_asn64, hand_asm) from input assembly and select matching target rules.",
    )
    group.add_argument(
        "--synth-structs",
        dest="synth_structs",
        action="store_true",
        default=False,
        help="Auto-synthesize anonymous typedef structs from M2C_FIELD accesses on pointer parameters/locals (requires --valid-syntax).",
    )
    group.add_argument(
        "--passes",
        "-P",
        dest="passes",
        metavar="N",
        type=int,
        default=2,
        help="Number of translation passes to perform. Each pass may improve type resolution and produce better "
        "output, particularly when decompiling multiple functions. Default: 2",
    )
    group.add_argument(
        "--stop-on-error",
        dest="stop_on_error",
        action="store_true",
        help="Stop when encountering any error",
    )
    group.add_argument(
        "--void",
        dest="void",
        action="store_true",
        help="Assume the decompiled function returns void",
    )
    group.add_argument(
        "--gotos-only",
        dest="ifs",
        action="store_false",
        help="Disable control flow generation; emit gotos for everything",
    )
    group.add_argument(
        "--no-ifs",
        dest="ifs",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--no-switches",
        dest="switch_detection",
        action="store_false",
        help=(
            "Disable detecting irregular switch statements from if trees. "
            "Jump tables switches are still emitted."
        ),
    )
    group.add_argument(
        "--no-andor",
        dest="andor_detection",
        action="store_false",
        help="Disable detection of &&/||",
    )
    group.add_argument(
        "--no-unk-inference",
        dest="unk_inference",
        action="store_false",
        help=(
            "Disable type inference on unknown struct fields & unknown global symbol types. "
            "See the README for more information on unknown inference."
        ),
    )
    group.add_argument(
        "--no-stack-spill",
        dest="stack_spill_detection",
        action="store_false",
        help=(
            "Disable stack spilling detection, which introduces unnecessary "
            "temporaries in unoptimized code instead of using the stack."
        ),
    )
    group.add_argument(
        "--heuristic-strings",
        dest="heuristic_strings",
        action="store_true",
        help="Heuristically detect strings in rodata even when not defined using .asci/.asciz.",
    )
    group.add_argument(
        "--reg-vars",
        metavar="REGISTERS",
        dest="reg_vars",
        help="Use single variables instead of temps/phis for the given "
        "registers (comma separated)",
    )
    group.add_argument(
        "--goto",
        metavar="PATTERN",
        dest="goto_patterns",
        action="append",
        default=["GOTO"],
        help="Emit gotos for branches on lines containing this substring "
        '(possibly within a comment). Default: "GOTO". Multiple '
        "patterns are allowed.",
    )
    group.add_argument(
        "--pdb-translate",
        dest="pdb_translate",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    group.add_argument(
        "--disable-gc",
        dest="disable_gc",
        action="store_true",
        help="Disable Python garbage collection. Can improve performance at "
        "the risk of running out of memory.",
    )
    group.add_argument(
        "--union-field",
        metavar="STRUCT:FIELD",
        dest="union_fields",
        action="append",
        default=[],
        help="Specify which field to use for a union. "
        "Format: STRUCT_NAME:FIELD_NAME (e.g., MyUnion:int_value). "
        "Can be specified multiple times for different unions.",
    )

    args = parser.parse_args(flags)
    reg_vars = args.reg_vars.split(",") if args.reg_vars else []
    preproc_defines: Dict[str, Optional[int]] = {d: None for d in args.undefined}
    for d in args.defined:
        parts = d.split("=", 1)
        preproc_defines[parts[0]] = int(parts[1], 0) if len(parts) >= 2 else 1

    coding_style = CodingStyle(
        newline_after_function=args.allman or args.knr,
        newline_after_if=args.allman,
        newline_before_else=args.allman,
        switch_indent_level=2 if args.indent_switch_contents else 1,
        pointer_style_left=args.pointer_style == "left",
        unknown_underscore=args.unknown_underscore,
        hex_case=args.hex_case,
        comment_style=args.comment_style,
        comment_column=args.comment_column,
    )

    functions: List[Union[int, str]] = []
    for fn in args.functions:
        try:
            functions.append(int(fn))
        except ValueError:
            functions.append(fn)

    # Parse union field overrides
    union_field_overrides: Dict[str, str] = {}
    for override in args.union_fields:
        parts = override.split(":", 1)
        if len(parts) != 2:
            print(
                f"Error: Invalid union field override '{override}'. "
                "Expected format: STRUCT_NAME:FIELD_NAME",
                file=sys.stderr,
            )
            sys.exit(1)
        struct_name, field_name = parts
        union_field_overrides[struct_name] = field_name

    # The debug output interferes with the visualize output
    if args.visualize_flowgraph is not None:
        args.debug = False
        args.debug_patterns = False

    return Options(
        filenames=args.filenames,
        function_indexes_or_names=functions,
        debug=args.debug,
        debug_patterns=args.debug_patterns,
        stacktrace=args.stacktrace,
        void=args.void,
        ifs=args.ifs,
        switch_detection=args.switch_detection,
        andor_detection=args.andor_detection,
        skip_casts=args.skip_casts,
        zfill_constants=args.zfill_constants,
        force_decimal=args.force_decimal,
        heuristic_strings=args.heuristic_strings,
        reg_vars=reg_vars,
        goto_patterns=args.goto_patterns,
        stop_on_error=args.stop_on_error,
        print_assembly=args.print_assembly,
        visualize_flowgraph=args.visualize_flowgraph,
        visualize_format=args.visualize_format,
        c_contexts=args.c_contexts,
        use_cache=args.use_cache,
        dump_typemap=args.dump_typemap,
        pdb_translate=args.pdb_translate,
        preproc_defines=preproc_defines,
        coding_style=coding_style,
        sanitize_tracebacks=args.sanitize_tracebacks,
        valid_syntax=args.valid_syntax,
        global_decls=args.global_decls,
        target=args.target,
        print_stack_structs=args.print_stack_structs,
        unk_inference=args.unk_inference,
        stack_spill_detection=args.stack_spill_detection,
        passes=args.passes,
        incbin_dirs=args.incbin_dirs,
        deterministic_vars=args.deterministic_vars,
        descending_regs=args.descending_regs,
        backwards_bss=args.backwards_bss,
        disable_gc=args.disable_gc,
        union_field_overrides=union_field_overrides,
        detect_compiler=args.detect_compiler,
        synth_structs=args.synth_structs,
    )


def main() -> None:
    # Large functions can sometimes require a higher recursion limit than the
    # CPython default. Cap to INT_MAX to avoid an OverflowError, though.
    sys.setrecursionlimit(min(2**31 - 1, 10 * sys.getrecursionlimit()))
    options = parse_flags(sys.argv[1:])
    if options.disable_gc:
        gc.disable()
        gc.set_threshold(0)
    sys.exit(run(options))


if __name__ == "__main__":
    main()
