from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import struct
from typing import (
    Callable,
    DefaultDict,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .flow_graph import (
    BasicNode,
    ConditionalNode,
    FlowGraph,
    Node,
    ReturnNode,
    SwitchNode,
    TerminalNode,
)
from .options import Options, Target
from .translate import (
    AddressOf,
    BinaryOp,
    BlockInfo,
    Cast,
    CommaConditionExpr,
    Condition,
    EvalOnceExpr,
    EvalOnceStmt,
    ExprCondition,
    Expression,
    Formatter,
    FunctionInfo,
    GlobalSymbol,
    Literal,
    NaivePhiExpr,
    PlannedPhiExpr,
    SetNaivePhiStmt,
    Statement as TrStatement,
    StoreStmt,
    StructAccess,
    SwitchControl,
    UnaryOp,
    _declared_c_type,
    _expr_c_is_pointer,
    _is_c_float_type,
    early_unwrap,
    early_unwrap_ints,
    fold_bool_bitwise,
    format_expr,
    get_block_info,
    is_trivial_expression,
    late_unwrap,
    simplify_condition,
)
from .types import Type


@dataclass
class Context:
    flow_graph: FlowGraph
    fmt: Formatter
    options: Options
    is_void: bool = True
    switch_nodes: Dict[Node, int] = field(default_factory=dict)
    case_nodes: DefaultDict[Node, List[Tuple[SwitchIndex, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )
    goto_nodes: Set[Node] = field(default_factory=set)
    emitted_nodes: Set[Node] = field(default_factory=set)
    has_warned: bool = False
    loop_stack: List[Tuple[Optional[Node], Optional[Node]]] = field(
        default_factory=list
    )
    switch_stack: List[SwitchIndex] = field(default_factory=list)
    return_type: Optional[Type] = None

    def add_switch(self, node: Node) -> SwitchIndex:
        self.switch_nodes[node] = 0
        return SwitchIndex(self, node)


@dataclass
class IfElseStatement:
    condition: Condition
    if_body: Body
    else_body: Optional[Body] = None

    def should_write(self) -> bool:
        return True

    def format(self, fmt: Formatter) -> str:
        space = fmt.indent("")
        condition = simplify_condition(self.condition)
        if fmt.fold_gcc_bool_bitwise:
            condition = simplify_condition(fold_bool_bitwise(condition))
        if_b = self.if_body
        else_b = self.else_body
        if (
            fmt.fold_gcc_bool_bitwise
            and else_b is not None
            and not else_b.is_empty()
            and else_b.get_lone_if_statement() is None
            and if_b.get_lone_if_statement() is None
            and isinstance(condition, UnaryOp)
            and condition.op == "!"
        ):
            condition = simplify_condition(condition.expr)
            if_b, else_b = else_b, if_b
        cond_str = format_expr(condition, fmt)
        after_ifelse = f"\n{space}" if fmt.coding_style.newline_after_if else " "
        before_else = f"\n{space}" if fmt.coding_style.newline_before_else else " "
        with fmt.indented():
            if_str = "\n".join(
                [
                    f"{space}if ({cond_str}){after_ifelse}{{",
                    if_b.format(fmt),  # has its own indentation
                    f"{space}}}",
                ]
            )
        if else_b is not None and not else_b.is_empty():
            sub_if = else_b.get_lone_if_statement()
            if sub_if:
                sub_if_str = sub_if.format(fmt).lstrip()
                else_str = f"{before_else}else {sub_if_str}"
            else:
                with fmt.indented():
                    else_str = "\n".join(
                        [
                            f"{before_else}else{after_ifelse}{{",
                            else_b.format(fmt),
                            f"{space}}}",
                        ]
                    )
            if_str = if_str + else_str
        return if_str


@dataclass
class SwitchIndex:
    context: Context
    node: Node

    def to_comment(self, fmt: Formatter) -> Optional[str]:
        index = self.context.switch_nodes[self.node]
        if len(self.context.switch_nodes) == 1:
            # There is only one switch in this function, no need to label
            return None
        return f"switch {index + 1}"


@dataclass
class SwitchStatement:
    jump: SwitchControl
    body: Body
    # If there are multiple switch statements in a single function, each is given a
    # unique index starting at 1. This is used in comments to make control flow clear.
    index: SwitchIndex

    def should_write(self) -> bool:
        return True

    def format(self, fmt: Formatter) -> str:
        lines = []
        comments = []
        body_is_empty = self.body.is_empty()
        comment = self.index.to_comment(fmt)
        if comment:
            comments.append(comment)
        if self.jump.is_irregular:
            comments.append("irregular")
        elif self.jump.num_cases is None:
            comments.append("unable to parse jump table")
        elif self.jump.jump_table is not None and body_is_empty:
            comments.append(f"jump table: {self.jump.jump_table.c_symbol_name}")
        ctrl_expr = self.jump.control_expr
        ctrl_str = format_expr(ctrl_expr, fmt)
        if fmt.valid_syntax and not ctrl_expr.type.is_int():
            ctrl_str = f"(s32)({ctrl_str})"
        head = f"switch ({ctrl_str})"
        if body_is_empty:
            lines.append(fmt.with_comments(f"{head};", comments))
        else:
            if fmt.coding_style.newline_after_if:
                lines.append(fmt.with_comments(f"{head}", comments))
                lines.append(fmt.indent("{"))
            else:
                lines.append(fmt.with_comments(f"{head} {{", comments))
            with fmt.indented(fmt.coding_style.switch_indent_level):
                lines.append(self.body.format(fmt))
            lines.append(fmt.indent("}"))
        return "\n".join(lines)


@dataclass
class SimpleStatement:
    contents: Optional[Union[str, TrStatement]]
    comments: Sequence[Union[str, Callable[[Formatter], Optional[str]]]] = field(
        default_factory=list
    )
    is_jump: bool = False
    indent: int = 0

    def should_write(self) -> bool:
        return self.contents is not None or bool(self.comments)

    def format(self, fmt: Formatter) -> str:
        if self.contents is None:
            content = ""
        elif isinstance(self.contents, str):
            content = self.contents
        else:
            content = self.contents.format(fmt)

        comments = []
        for c in self.comments:
            if isinstance(c, str):
                comments.append(c)
            else:
                co = c(fmt)
                if co is not None:
                    comments.append(co)

        return fmt.with_comments(content, comments, indent=self.indent)

    def clear(self) -> None:
        self.contents = None
        self.comments = []


@dataclass
class LabelStatement:
    context: Context
    node: Node
    enclosing_switch: Optional[SwitchIndex] = None

    def _active_cases(self) -> List[Tuple[SwitchIndex, str]]:
        cases = self.context.case_nodes.get(self.node, [])
        if self.context.fmt.valid_syntax and self.enclosing_switch is not None:
            return [(idx, lbl) for idx, lbl in cases if idx == self.enclosing_switch]
        return cases

    def should_write(self) -> bool:
        return self.node in self.context.goto_nodes or bool(self._active_cases())

    def format(self, fmt: Formatter) -> str:
        lines = []
        if self.node in self.context.case_nodes:
            for index, case_label in self._active_cases():
                comment = index.to_comment(fmt)
                comments = [comment] if comment else []
                lines.append(fmt.with_comments(f"{case_label}:", comments, indent=-1))
        if self.node in self.context.goto_nodes:
            lines.append(f"{label_for_node(self.context, self.node)}:")
        return "\n".join(lines)


@dataclass
class DoWhileLoop:
    body: Body
    condition: Condition

    def should_write(self) -> bool:
        return True

    def format(self, fmt: Formatter) -> str:
        space = fmt.indent("")
        after_do = f"\n{space}" if fmt.coding_style.newline_after_if else " "
        condition = simplify_condition(self.condition)
        if fmt.fold_gcc_bool_bitwise:
            condition = simplify_condition(fold_bool_bitwise(condition))
        cond = format_expr(condition, fmt)
        with fmt.indented():
            return "\n".join(
                [
                    f"{space}do{after_do}{{",
                    self.body.format(fmt),
                    f"{space}}} while ({cond});",
                ]
            )


Statement = Union[
    SimpleStatement,
    IfElseStatement,
    LabelStatement,
    SwitchStatement,
    DoWhileLoop,
]


@dataclass
class Body:
    print_node_comment: bool
    statements: List[Statement] = field(default_factory=list)

    def extend(self, other: Body) -> None:
        """Add the contents of `other` into ourselves"""
        self.print_node_comment |= other.print_node_comment
        self.statements.extend(other.statements)

    def add_node(self, node: Node, comment_empty: bool) -> None:
        block_info = get_block_info(node)
        statements = block_info.statements_to_write()

        # Add node header comment
        if self.print_node_comment and (statements or comment_empty):
            self.add_comment(f"Node {node.name()}")
        # Add node contents
        for item in statements:
            self.statements.append(SimpleStatement(item))

    def add_statement(self, statement: Statement) -> None:
        self.statements.append(statement)

    def add_comment(self, contents: str) -> None:
        self.add_statement(SimpleStatement(None, comments=[contents]))

    def add_if_else(self, if_else: IfElseStatement) -> None:
        if if_else.else_body is None or if_else.if_body.ends_in_jump():
            # We now know that we have an IfElseStatement like `if (A) { B; goto C; } else { D; }`
            # where `D` may be empty. We can rewrite this into `if (A) { B; goto C; } D;`
            # which reduces indentation to make the output more readable.

            # Append the final outermost `if_else`, without an `else_body` and rewritten to try
            # to avoid CommaConditionExprs.
            self.statements.append(rewrite_if_ands(if_else.condition, if_else.if_body))

            # Move the original `else_body` out of the block (if set)
            if if_else.else_body is not None:
                self.extend(if_else.else_body)
        else:
            # Simple case; perform no further rewrites
            self.statements.append(if_else)

    def add_do_while_loop(self, do_while_loop: DoWhileLoop) -> None:
        self.statements.append(do_while_loop)

    def add_switch(self, switch: SwitchStatement) -> None:
        self.add_statement(switch)

    def is_empty(self) -> bool:
        return not any(statement.should_write() for statement in self.statements)

    def ends_in_jump(self) -> bool:
        """
        Returns True if the body ends in an unconditional jump (`goto` or `return`),
        which may allow for some syntax transformations.
        For example, this is True for bodies ending in a ReturnNode, because
        `return ...;` statements are marked with is_jump.
        This function is conservative: it only returns True if we're
        *sure* if the control flow won't continue past the Body boundary.
        """
        for statement in self.statements[::-1]:
            if not statement.should_write():
                continue
            return isinstance(statement, SimpleStatement) and statement.is_jump
        return False

    def get_lone_if_statement(self) -> Optional[IfElseStatement]:
        """If the body consists solely of one IfElseStatement, return it, else None."""
        ret: Optional[IfElseStatement] = None
        for statement in self.statements:
            if statement.should_write():
                if not isinstance(statement, IfElseStatement) or ret:
                    return None
                ret = statement
        return ret

    def elide_empty_returns(self) -> None:
        """Remove `return;` statements from the end of the body.
        If the final statement is an if-else block, recurse into it."""
        for statement in self.statements[::-1]:
            if (
                isinstance(statement, SimpleStatement)
                and statement.contents == "return;"
            ):
                statement.clear()
            if not statement.should_write():
                continue
            if isinstance(statement, IfElseStatement):
                statement.if_body.elide_empty_returns()
                if statement.else_body is not None:
                    statement.else_body.elide_empty_returns()
            # We could also do this to SwitchStatements, but the generally
            # preferred style is to keep the final return/break
            break

    def format(self, fmt: Formatter) -> str:
        return "\n".join(
            statement.format(fmt)
            for statement in self.statements
            if statement.should_write()
        )


def rewrite_if_ands(condition: Condition, if_body: Body) -> IfElseStatement:
    """
    Iterate through the left-heavy `&&`-joined subconditions in `condition`, checking
    or CommaConditionExprs. When encountered, convert the original if statement into
    a series of nested if's.

    This can transform input like:      if (cond1 && cond2 && cond3) { if_body }
    into nested ifs like:               if (cond1) { if (cond2) { if (cond3) { if_body } } }
    ...when `cond2` and `cond3` are CommaConditionExprs, which avoids the need for the comma operator.

    Warning: This rewrite is only valid if there is no else block in the original if
    statement, or if `if_body` ends in a jump.
    """
    outer_cond: Condition = condition
    inner_conds: List[Condition] = []
    while (
        isinstance(outer_cond, BinaryOp)
        and isinstance(outer_cond.left, Condition)
        and outer_cond.op == "&&"
        and isinstance(outer_cond.right, Condition)
    ):
        # Move the iterator forward
        cond = outer_cond.right
        outer_cond = outer_cond.left

        if not isinstance(cond, CommaConditionExpr):
            inner_conds.append(cond)
        else:
            # Rewrite the CommaConditionExpr into a nested IfElseStatement.
            # Start by joining all of the iterated `inner_conds` together, following
            # the same left-heavy pattern used in try_make_if_condition.
            inner_cond = cond.condition
            while inner_conds:
                inner_cond = join_conditions(inner_cond, "&&", inner_conds.pop())

            # Split the `if` into two nested `if`s, to move the CommaConditionExpr and
            # all of the `inner_conds` into an inner if statement. After moving them,
            # we can drop them from the outer if statement (`condition`).
            new_body = Body(print_node_comment=if_body.print_node_comment)
            for stmt in cond.statements:
                new_body.add_statement(SimpleStatement(stmt))
            new_body.add_if_else(
                IfElseStatement(
                    condition=inner_cond,
                    if_body=if_body,
                    else_body=None,
                )
            )
            if_body = new_body
            condition = outer_cond

    return IfElseStatement(condition=condition, if_body=if_body, else_body=None)


def label_for_node(context: Context, node: Node) -> str:
    if node.loop:
        return f"loop_{node.block.index}"
    else:
        return f"block_{node.block.index}"


def _resolve_trivial_return_node(node: Node) -> Optional[ReturnNode]:
    """Return the terminal ReturnNode if `node` is a trivial constant/void return (or empty jump to one)."""
    cur: Node = node
    for _ in range(2):
        if isinstance(cur, ReturnNode):
            if cur.block.is_safeguard:
                return None
            info = cur.block.block_info
            if info is None or not isinstance(info, BlockInfo):
                return None
            if info.statements_to_write():
                return None
            if info.return_value is not None and not is_trivial_expression(
                early_unwrap(info.return_value)
            ):
                return None
            return cur
        if isinstance(cur, BasicNode) and not cur.block.is_safeguard:
            info = cur.block.block_info
            if info is None or not isinstance(info, BlockInfo):
                return None
            if info.statements_to_write():
                return None
            succ = cur.successor
            if isinstance(succ, ReturnNode) and succ.parents == [cur]:
                cur = succ
                continue
        return None
    return None


def emit_node(context: Context, node: Node, body: Body) -> bool:
    """
    Try to emit a node for the first time, together with a label for it.
    The label is only printed if something jumps to it, e.g. a loop.

    For return nodes, it's preferred to emit multiple copies, rather than
    goto'ing a single return statement.

    For other nodes that were already emitted, instead emit a goto.
    Since nodes represent positions in assembly, and we use phi's for preserved
    variable contents, this will end up semantically equivalent. This can happen
    sometimes when early returns/continues/|| are not detected correctly, and
    this hints at that situation better than if we just blindly duplicate the block
    """
    if node in context.emitted_nodes:
        # TODO: Treating ReturnNode as a special case and emitting it repeatedly
        # hides the fact that we failed to fold the control flow. Maybe remove?
        if not isinstance(node, ReturnNode):
            emit_goto(context, node, body)
            return False
        else:
            if (
                not context.fmt.valid_syntax
                or context.options.target.compiler != Target.CompilerEnum.GCC
                or (
                    _resolve_trivial_return_node(node) is None
                    and bool(get_block_info(node).statements_to_write())
                )
            ):
                body.add_comment(
                    f"Duplicate return node #{node.name()}. Try simplifying control flow for better match"
                )
    else:
        body.add_statement(
            LabelStatement(
                context,
                node,
                context.switch_stack[-1] if context.switch_stack else None,
            )
        )
        context.emitted_nodes.add(node)

    body.add_node(node, comment_empty=True)
    if isinstance(node, ReturnNode):
        emit_return(context, node, body)
    return True


def emit_goto(context: Context, target: Node, body: Body) -> None:
    assert not isinstance(target, TerminalNode), "cannot goto a TerminalNode"
    if (
        context.fmt.valid_syntax
        and context.options.target.compiler == Target.CompilerEnum.GCC
        and context.loop_stack
    ):
        cont_tgt, brk_tgt = context.loop_stack[-1]
        if brk_tgt is not None and target == brk_tgt:
            body.add_statement(SimpleStatement("break;", is_jump=True))
            return
        if cont_tgt is not None and target == cont_tgt:
            body.add_statement(SimpleStatement("continue;", is_jump=True))
            return
    if context.fmt.valid_syntax:
        ret_node = _resolve_trivial_return_node(target)
        if ret_node is not None:
            emit_return(context, ret_node, body)
            return
    label = label_for_node(context, target)
    context.goto_nodes.add(target)
    body.add_statement(SimpleStatement(f"goto {label};", is_jump=True))


def add_labels_for_switch(
    context: Context,
    node: Node,
    case_type: Type,
    cases: List[Tuple[int, Node]],
    default_node: Optional[Node],
) -> SwitchIndex:
    assert cases, "jtbl list must not be empty"
    switch_index = context.add_switch(node)

    # Force hex for case labels if the highest label is above 50, and there are no negative labels
    indexes = sorted([i for i, _ in cases])
    use_hex = context.fmt.coding_style.hex_case or (
        min(indexes) >= 0 and max(indexes) > 50
    )

    # Keep track of which labels we skipped because they weren't required
    skipped_labels: List[Tuple[Node, Tuple[SwitchIndex, str]]] = []
    emitted_label_count = 0

    # Mark which labels we need to emit
    for index, target in cases:
        enum_name = case_type.get_enum_name(index)
        if enum_name:
            case_label = f"case {enum_name}"
        elif use_hex:
            if index < 0:
                case_label = f"case -0x{-index:X}"
            else:
                case_label = f"case 0x{index:X}"
        else:
            case_label = f"case {index}"

        # Do not emit extra `case N:` labels for the `default:` block, skip the
        # switch block entirely, or are just jumps to these kinds of nodes.
        if is_empty_goto(target, default_node) or is_empty_goto(
            target, node.immediate_postdominator
        ):
            skipped_labels.append((target, (switch_index, case_label)))
        else:
            context.case_nodes[target].append((switch_index, case_label))
            emitted_label_count += 1

    if default_node is not None:
        # `None` is a sentinel value to mark the `default:` block
        context.case_nodes[default_node].append((switch_index, "default"))
        emitted_label_count += 1

    # If a switch statement only has a few labels, the compiler will prefer to emit
    # a series of branches instead of using a jump table. It's sometimes possible to
    # force a jump table by including extra labels, even if they're redundant.
    # The exact threshold depends on the compiler & exact structure.
    # These labels may look redundant or be outside of the `switch (...) { ... }` block.
    if emitted_label_count < 5:
        for target, label in skipped_labels:
            context.case_nodes[target].append(label)

    return switch_index


def switch_guard_expr(node: Node) -> Optional[Expression]:
    """
    Check if `node` is a ConditionalNode for checking the bounds of a SwitchNode's
    control expression. If it is, return the control expression, otherwise return None.
    ConditionalNodes matching this pattern can usually be combined with the successor
    SwitchNode in the output.
    """
    if not isinstance(node, ConditionalNode):
        return None
    cond = get_block_info(node).branch_condition
    assert cond is not None

    switch_node = node.fallthrough_edge
    if not isinstance(switch_node, SwitchNode):
        return None
    switch_block_info = get_block_info(switch_node)
    assert switch_block_info.switch_control is not None

    # The SwitchNode must have no statements, and the conditional
    # from the ConditionalNode must properly check the jump table bounds.
    if (
        switch_node.parents == [node]
        and not switch_block_info.statements_to_write()
        and switch_block_info.switch_control.matches_guard_condition(cond)
    ):
        return switch_block_info.switch_control.control_expr
    return None


def is_empty_goto(node: Node, end: Optional[Node]) -> bool:
    """Return True if `node` represents a jump to `end` without any other statements"""
    if end is None:
        return False
    seen_nodes = {node}
    while True:
        if node == end:
            return True
        block_info = get_block_info(node)
        if block_info.statements_to_write():
            return False
        if (
            isinstance(node, ReturnNode)
            and isinstance(end, TerminalNode)
            and block_info.return_value is None
        ):
            # An empty return counts as a jump to the TerminalNode
            return True
        elif isinstance(node, BasicNode):
            node = node.successor
            if node in seen_nodes:
                return False
            seen_nodes.add(node)
        else:
            return False
    return False


def gather_any_comma_conditions(block_info: BlockInfo) -> Condition:
    branch_condition = block_info.branch_condition
    assert branch_condition is not None
    comma_statements = block_info.statements_to_write()
    if comma_statements:
        assert not isinstance(branch_condition, CommaConditionExpr)
        return CommaConditionExpr(comma_statements, branch_condition)
    else:
        return branch_condition


@dataclass(frozen=True)
class Bounds:
    """
    Utility class for tracking possible switch control values across multiple
    conditional branches.
    """

    lower: int = -(2**31)  # `INT32_MAX`
    upper: int = (2**32) - 1  # `UINT32_MAX`
    holes: Set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        assert self.lower <= self.upper

    def without(self, hole: int) -> Bounds:
        return replace(self, holes=self.holes | {hole})

    def at_most(self, val: int) -> Bounds:
        if self.lower <= val <= self.upper:
            return replace(self, upper=val)
        elif val > self.upper:
            return self
        else:
            return Bounds.empty()

    def at_least(self, val: int) -> Bounds:
        if self.lower <= val <= self.upper:
            return replace(self, lower=val)
        elif val < self.lower:
            return self
        else:
            return Bounds.empty()

    def values(self, *, max_count: int) -> Optional[List[int]]:
        values: List[int] = []
        for i in range(self.lower, self.upper + 1):
            if i not in self.holes:
                values.append(i)
                if len(values) > max_count:
                    return None
        return values

    @staticmethod
    def empty() -> Bounds:
        return Bounds(lower=0, upper=0, holes={0})


def try_make_if_condition(
    chained_cond_nodes: List[ConditionalNode], end: Node
) -> Optional[Tuple[Condition, Node, Optional[Node]]]:
    """
    Try to express the nodes in `chained_cond_nodes` as a single `Condition` `cond`
    to make an if-else statement. `end` is the immediate postdominator of the first
    node in `chained_cond_nodes`, and is the node following the if-else statement.

    Returns a tuple of `(cond, if_node, else_node)` representing:
    ```
        if (cond) {
            goto if_node;
        } else {
            goto else_node;
        }
    ```
    If `else_node` is `None`, then the else block is empty and can be omitted.

    This function returns `None` if the topology of `chained_cond_nodes` cannot
    be represented by a single `Condition`.
    """
    start_node = chained_cond_nodes[0]
    if_node = chained_cond_nodes[-1].fallthrough_edge
    else_node: Optional[Node] = chained_cond_nodes[-1].conditional_edge
    assert else_node is not None

    # Check that all edges point "forward" to other nodes in the if statement
    # and translate this DAG of nodes into a dict we can easily modify
    allowed_nodes = set(chained_cond_nodes) | {if_node, else_node}
    node_cond_edges: Dict[ConditionalNode, Tuple[Condition, Node, Node]] = {}
    for node in chained_cond_nodes:
        if (
            node.conditional_edge not in allowed_nodes
            or node.fallthrough_edge not in allowed_nodes
        ):
            # Not a valid set of chained_cond_nodes
            return None
        allowed_nodes.remove(node)

        block_info = get_block_info(node)
        if node is start_node:
            # The first condition in an if-statement will have unrelated
            # statements in its to_write list, which our caller will already
            # have emitted. Avoid emitting them twice.
            cond = block_info.branch_condition
            assert isinstance(cond, Condition)
        else:
            # Otherwise, these statements will be added to the condition
            cond = gather_any_comma_conditions(block_info)

        node_cond_edges[node] = (cond, node.conditional_edge, node.fallthrough_edge)

    # Iteratively (try to) reduce the nodes into a single condition
    #
    # This is done through a process similar to "Rule T2" used in interval analysis
    # of control flow graphs, see ref. slides 17-21 of:
    # http://misailo.web.engr.illinois.edu/courses/526-sp17/lec1.pdf
    #
    # We have already ensured that all edges point forward (no loops), and there
    # are no incoming edges to internal nodes from outside the chain.
    #
    # Pick the first pair of nodes which form one of the 4 possible reducible
    # subgraphs, and then "collapse" them together by combining their conditions
    # and adjusting their edges. This process is repeated until no more changes
    # are possible, and is a success if there is exactly 1 condition left.
    while True:
        # Calculate the parents for each node in our subgraph
        node_parents: Dict[ConditionalNode, List[ConditionalNode]] = {
            node: [] for node in node_cond_edges
        }
        for node in node_cond_edges:
            for child in node_cond_edges[node][1:]:
                if child not in (if_node, else_node):
                    assert isinstance(child, ConditionalNode)
                    node_parents[child].append(node)

        # Find the first pair of nodes which form a reducible pair: one will always
        # be the *only* parent of the other.
        # Note: we do not include `if_node` or `else_node` in this search
        for child, parents in node_parents.items():
            if len(parents) != 1:
                continue
            parent = parents[0]
            child_cond, child_if, child_else = node_cond_edges[child]
            parent_cond, parent_if, parent_else = node_cond_edges[parent]

            # The 4 reducible subgraphs, see ref. slides 21-22 of:
            # https://www2.cs.arizona.edu/~collberg/Teaching/553/2011/Resources/ximing-slides.pdf
            # In summary:
            #   - The child must have exactly one incoming edge, from the parent
            #   - The parent's other edge must be in common with one of the child's edges
            #   - Replace the condition with a combined condition from the two nodes
            #   - Replace the parent's edges with the child's edges
            if parent_if is child_if and parent_else is child:
                parent_else = child_else
                cond = join_conditions(parent_cond, "||", child_cond)
            elif parent_if is child_else and parent_else is child:
                parent_else = child_if
                cond = join_conditions(parent_cond, "||", child_cond.negated())
            elif parent_if is child and parent_else is child_if:
                parent_if = child_else
                cond = join_conditions(parent_cond, "&&", child_cond.negated())
            elif parent_if is child and parent_else is child_else:
                parent_if = child_if
                cond = join_conditions(parent_cond, "&&", child_cond)
            else:
                continue

            # Modify the graph by replacing `parent`'s condition/edges, and deleting `child`
            node_cond_edges[parent] = (cond, parent_if, parent_else)
            node_cond_edges.pop(child)
            break
        else:
            # No pair was found, we're done!
            break

    # Were we able to collapse all conditions from chained_cond_nodes into one?
    if len(node_cond_edges) != 1 or start_node not in node_cond_edges:
        return None
    cond, left_node, right_node = node_cond_edges[start_node]

    # Negate the condition if the if/else nodes are backwards
    if (left_node, right_node) == (else_node, if_node):
        cond = cond.negated()
    else:
        assert (left_node, right_node) == (if_node, else_node)

    # Check if the if/else needs an else block
    if else_node is end:
        else_node = None
    elif if_node is end:
        # This is rare, but re-write if/else statements with an empty if body
        # from `if (cond) {} else { else_node; }` into `if (!cond) { else_node; }`
        cond = cond.negated()
        if_node = else_node
        else_node = None

    return (cond, if_node, else_node)


def try_build_irregular_switch(
    context: Context, start: Node, end: Node
) -> Optional[SwitchStatement]:
    """
    Look for irregular switch-like structures from nested ConditionalNodes & SwitchNodes.
    If one is found, return the corresponding SwitchStatement; otherwise, return None.

    Both IDO & GCC can convert switch statements into a tree of comparisons & jump tables.
    We try to identify the largest contiguous tree of ConditionalNodes & SwitchNodes that
    all compare the same variable (`var_expr`). SwitchNodes and `(x == N)` ConditionalNodes
    represent jumps to specific case labels, whereas comparisons like `(x < N)` are
    primarily used to manage the overall tree depth.
    """
    # The start node must either be an if
    if not isinstance(start, ConditionalNode):
        return None

    assert end in start.postdominators
    start_block_info = get_block_info(start)
    control_expr = switch_guard_expr(start)
    var_expr: Optional[Expression] = None

    # Try to extract the switch's control expression
    if control_expr is not None:
        # `if (x >= len(jump_table))`: var_expr is `x`
        var_expr = control_expr
    elif start_block_info.branch_condition is not None:
        start_cond = simplify_condition(start_block_info.branch_condition)
        if (
            start_cond is not None
            and isinstance(start_cond, BinaryOp)
            and isinstance(start_cond.right, Literal)
        ):
            # `if (x == N)`: var_expr is `x`
            # The `start_cond.op` is checked in the first iter of the while loop below
            var_expr = start_cond.left
    if var_expr is None:
        return None

    # Unwrap EvalOnceExpr's and Cast's; ops like `<=` always include an `(s32)` cast
    uw_var_expr = early_unwrap_ints(var_expr)
    # Nodes we need to visit & their bounds, initially just the `start` node over a full int32
    node_queue: List[Tuple[Node, Bounds]] = [(start, Bounds())]
    # Nodes we have already visited, to avoid infinite loops
    visited_nodes: Set[Node] = set()
    # Nodes that have no statements, and should be marked as emitted if we emit a SwitchStatement.
    # A ConditionalNode like `if (x == N)` isn't directly emitted; it's replaced by a `case N:` label
    # This also includes empty BasicNodes & ReturnNodes that jump directly to the end
    nodes_to_mark_emitted: Set[Node] = set()
    # Map of label -> node. Similar to SwitchNode.cases, but the labels may not be contiguous
    cases: Dict[int, Node] = {}
    # The `default:`-labeled node, if found
    default_node: Optional[Node] = None
    # Number of "irregular" comparison nodes used (SwitchNodes & ConditionalNodes that aren't guards)
    irregular_comparison_count = 0

    while node_queue:
        node, bounds = node_queue.pop()
        if node in visited_nodes or node == end or node == default_node:
            continue
        visited_nodes.add(node)
        block_info = get_block_info(node)

        if node != start and block_info.statements_to_write():
            # Unless the node is the start node, it cannot have any statements to write
            pass

        elif is_empty_goto(node, end):
            # Empty returns/gotos are special cases: the compiler may have folded
            # this node together with one outside the original interval. So, this node
            # may fail the `start not in node.dominators` check below.
            # Otherwise, treat these like empty BasicNodes.
            nodes_to_mark_emitted.add(node)
            if isinstance(node, BasicNode):
                node_queue.append((node.successor, bounds))
            continue

        elif start not in node.dominators or end not in node.postdominators:
            # The node must be within the [start, end] interval
            pass

        elif isinstance(node, BasicNode):
            # This node has no statements, so it is just a goto
            nodes_to_mark_emitted.add(node)
            node_queue.append((node.successor, bounds))
            continue

        elif isinstance(node, ConditionalNode):
            # If this is a "switch guard" `if` statement, continue iterating on both branches
            control_expr = switch_guard_expr(node)
            if (
                control_expr is not None
                and early_unwrap_ints(control_expr) == uw_var_expr
            ):
                # We can get away without adjusting the bounds here, even though the switch guard
                # puts a hole in our bounds. If the switch guard covers the range `[n, m]` inclusive,
                # the fallthrough edge is a jump table for these values, and the jump table doesn't
                # need the bounds. On the conditional side, we would only need to accurately track the
                # bounds to find an `n-1` or `m+1` case; however, we can assume these don't exist,
                # because they could have been part of the jump table (instead of a separate conditional).
                node_queue.append((node.fallthrough_edge, bounds))
                node_queue.append((node.conditional_edge, bounds))
                nodes_to_mark_emitted.add(node)
                continue

            # Check if the branch_condition is a comparison between var_expr and a Literal
            assert block_info.branch_condition is not None
            cond = simplify_condition(block_info.branch_condition)
            if (
                isinstance(cond, BinaryOp)
                and isinstance(cond.right, Literal)
                and early_unwrap_ints(cond.left) == uw_var_expr
            ):
                # IDO typically uses `x == N` and `x < N` patterns in these if trees, but it
                # will use `x != N` when it needs to jump backwards to an already-emitted block.
                # GCC will more freely use either `x == N` or `x != N`.
                # Examples from PM: func_8026E558, pr_load_npc_extra_anims
                val = cond.right.value
                if cond.op == "==":
                    if val in cases:
                        return None
                    cases[val] = node.conditional_edge
                    node_queue.append((node.fallthrough_edge, bounds.without(val)))
                elif cond.op == "!=" and (
                    node.block.index > node.conditional_edge.block.index
                    or context.options.target.compiler != Target.CompilerEnum.IDO
                ):
                    if val in cases:
                        return None
                    cases[val] = node.fallthrough_edge
                    node_queue.append((node.conditional_edge, bounds.without(val)))
                elif cond.op == "<":
                    node_queue.append((node.fallthrough_edge, bounds.at_least(val)))
                    node_queue.append((node.conditional_edge, bounds.at_most(val - 1)))
                elif cond.op == ">=":
                    node_queue.append((node.fallthrough_edge, bounds.at_most(val - 1)))
                    node_queue.append((node.conditional_edge, bounds.at_least(val)))
                elif cond.op == "<=":
                    node_queue.append((node.fallthrough_edge, bounds.at_least(val + 1)))
                    node_queue.append((node.conditional_edge, bounds.at_most(val)))
                elif cond.op == ">":
                    node_queue.append((node.fallthrough_edge, bounds.at_most(val)))
                    node_queue.append((node.conditional_edge, bounds.at_least(val + 1)))
                else:
                    return None
                irregular_comparison_count += 1
                nodes_to_mark_emitted.add(node)
                continue

        elif isinstance(node, SwitchNode):
            # The switch must use the same control expression
            if block_info.switch_control is None:
                return None
            if early_unwrap_ints(block_info.switch_control.control_expr) != uw_var_expr:
                return None
            # Add the cases from the inner switch to our dict of cases
            for i, case in enumerate(
                node.cases, start=block_info.switch_control.offset
            ):
                if i in cases:
                    return None
                cases[i] = case
            nodes_to_mark_emitted.add(node)
            irregular_comparison_count += 1
            continue

        values = bounds.values(max_count=1)
        if values and context.options.target.compiler != Target.CompilerEnum.IDO:
            # The bounds only have a few possible values, so add this node to the set of cases
            # IDO won't make implicit cases like this, however.
            for value in values:
                if value in cases:
                    return None
                cases[value] = node
            nodes_to_mark_emitted.add(node)
            continue

        # If we've gotten here, then the node is not a valid jump target for the switch,
        # unless it could be the `default:`-labeled node.
        if default_node is not None:
            return None
        if isinstance(node, ReturnNode) or (
            start in node.dominators and end in node.postdominators
        ):
            default_node = node

    # Need at least two irregular comparisons (to skip the regular ConditionalNode guard + SwitchNode pairs)
    # Need to combine at least 3 nodes into 2 distinct cases, otherwise it could be a plain if/else with ||
    if (
        irregular_comparison_count < 2
        or len(nodes_to_mark_emitted) < 3
        or len(set(cases.values())) < 2
    ):
        return None

    switch_index = add_labels_for_switch(
        context,
        start,
        var_expr.type,
        cases=list(cases.items()),
        default_node=default_node,
    )

    case_nodes = list(cases.values())
    if default_node is not None:
        case_nodes.append(default_node)
    switch = build_switch_statement(
        context,
        SwitchControl.irregular_from_expr(var_expr),
        case_nodes,
        switch_index,
        end,
    )
    context.emitted_nodes |= nodes_to_mark_emitted
    return switch


def build_conditional_subgraph(
    context: Context, start: ConditionalNode, end: Node
) -> IfElseStatement:
    """
    Output the subgraph between `start` and `end`, including the branch condition
    in the ConditionalNode `start`.

    This function detects "plain" if conditions, as well as conditions containing
    nested && and || terms.

    As generated by IDO and GCC, conditions with && and || terms are emitted in a
    very particular way. There will be a "chain" ConditionalNodes, where each node
    falls through to the next node in the chain.
    Each conditional edge from the nodes in this chain will go to one of:
        - The head of the if block body (`if_node`)
        - The head of the else block body (`else_node`)
        - A *later* conditional node in the chain (no loops)

    We know IDO likes to emit the assembly for basic blocks in the same order that
    they appear in the C source. So, we generally call the fallthrough of the final
    ConditionNode the `if_node` (unless it is empty). By construction, it will be
    an earlier node than the `else_node`.
    """
    # Find the longest fallthrough chain of ConditionalNodes.
    # This is the starting point for finding the complex &&/|| Condition
    # The conditional edges will be checked in later step
    curr_node: Node = start
    chained_cond_nodes: List[ConditionalNode] = []
    while True:
        assert isinstance(curr_node, ConditionalNode)
        chained_cond_nodes.append(curr_node)
        curr_node = curr_node.fallthrough_edge
        if not (
            # If &&/|| detection is disabled, then limit the condition to one node
            context.options.andor_detection
            # Only include ConditionalNodes
            and isinstance(curr_node, ConditionalNode)
            # Only include nodes that are postdominated by `end`
            and end in curr_node.postdominators
            # Exclude the `end` node
            and end is not curr_node
            # Exclude any loop nodes (except `start`)
            and not curr_node.loop
            # Exclude nodes with incoming edges that are not part of the condition
            and all(p in chained_cond_nodes for p in curr_node.parents)
            # Exclude guards for SwitchNodes (they may be elided)
            and not switch_guard_expr(curr_node)
        ):
            break

    # We want to take the largest chain of ConditionalNodes that can be converted to
    # a single condition with &&'s and ||'s. We start with the largest chain computed
    # above, and then trim it until it meets this criteria. The resulting chain will
    # always have at least one node.
    while True:
        assert chained_cond_nodes
        cond_result = try_make_if_condition(chained_cond_nodes, end)
        if cond_result:
            break
        # Shorten the chain by removing the last node, then try again.
        chained_cond_nodes.pop()
    cond, if_node, else_node = cond_result

    # Mark nodes that may have comma expressions in `cond` as emitted
    context.emitted_nodes.update(chained_cond_nodes[1:])

    # Build the if & else bodies
    else_body: Optional[Body] = None
    if else_node:
        else_body = build_flowgraph_between(context, else_node, end)
    if_body = build_flowgraph_between(context, if_node, end)

    return IfElseStatement(cond, if_body, else_body)


def join_conditions(left: Condition, op: str, right: Condition) -> Condition:
    assert op in ["&&", "||"]
    return BinaryOp(left, op, right, type=Type.boolean())


def emit_return(context: Context, node: ReturnNode, body: Body) -> None:
    ret_info = get_block_info(node)

    ret = ret_info.return_value
    if ret is not None:
        ret_str = format_expr(ret, context.fmt)
        if context.fmt.valid_syntax and context.return_type is not None:
            rt = context.return_type
            at = _declared_c_type(ret, context.fmt)
            if rt.is_pointer_or_array() and _is_c_float_type(at):
                ret_str = f"({rt.format(context.fmt)}) M2C_BITWISE(s32, {ret_str})"
            elif _is_c_float_type(rt) and _expr_c_is_pointer(ret):
                ret_str = f"M2C_BITWISE({rt.format(context.fmt)}, (s32)({ret_str}))"
        body.add_statement(SimpleStatement(f"return {ret_str};", is_jump=True))
        context.is_void = False
    else:
        body.add_statement(SimpleStatement("return;", is_jump=True))


def build_switch_statement(
    context: Context,
    jump: SwitchControl,
    case_nodes: List[Node],
    switch_index: SwitchIndex,
    end: Node,
) -> SwitchStatement:
    """
    This is a helper function for building both regular & irregular switch bodies.
    It returns a SwitchStatement with the body populated with the given set of nodes.
    The nodes must already be labeled with `add_labels_for_switch` before calling this.
    """
    switch_body = Body(print_node_comment=context.options.debug)

    # If there are any case labels to jump to the `end` node immediately after the
    # switch block, emit them as `case ...: break;` at the start of the switch block
    # instead. This avoids having "dangling" `case ...:` labels outside of the block.
    remaining_labels = []
    for index, case_label in context.case_nodes[end]:
        if index == switch_index:
            comments = [lambda fmt: index.to_comment(fmt)]
            switch_body.add_statement(
                SimpleStatement(f"{case_label}:", comments=comments, indent=-1)
            )
        else:
            remaining_labels.append((index, case_label))
    if len(remaining_labels) != len(context.case_nodes[end]):
        switch_body.add_statement(SimpleStatement("break;", is_jump=True))
        context.case_nodes[end] = remaining_labels

    # Move any case labels targeting already-emitted non-end nodes inside this switch
    # instead of allowing LabelStatement on an earlier node outside the switch to print them.
    deferred_cases: Dict[Node, List[Tuple[SwitchIndex, str]]] = {}
    for cn in dict.fromkeys(case_nodes):
        if cn is end or cn not in context.emitted_nodes:
            continue
        rem: List[Tuple[SwitchIndex, str]] = []
        mine: List[Tuple[SwitchIndex, str]] = []
        for idx, clbl in context.case_nodes[cn]:
            if idx == switch_index:
                mine.append((idx, clbl))
            else:
                rem.append((idx, clbl))
        if mine:
            context.case_nodes[cn] = rem
            deferred_cases[cn] = mine

    # Order case blocks by their position in the asm, not by their order in the jump table
    # (but use the order in the jump table to break ties)
    sorted_cases = sorted(
        set(case_nodes), key=lambda node: (node.block.index, case_nodes.index(node))
    )
    next_sorted_cases: List[Optional[Node]] = []
    next_sorted_cases.extend(sorted_cases[1:])
    next_sorted_cases.append(None)
    context.loop_stack.append((None, None))
    context.switch_stack.append(switch_index)
    try:
        for case, next_case in zip(sorted_cases, next_sorted_cases):
            if case in context.emitted_nodes or case is end:
                if case is not end:
                    my_deferred = list(deferred_cases.get(case, []))
                    if context.fmt.valid_syntax and case in context.case_nodes:
                        rem2: List[Tuple[SwitchIndex, str]] = []
                        for idx, clbl in context.case_nodes[case]:
                            if idx == switch_index:
                                my_deferred.append((idx, clbl))
                            else:
                                rem2.append((idx, clbl))
                        context.case_nodes[case] = rem2
                    if my_deferred:
                        for _, clbl in my_deferred:
                            comments = [lambda fmt: switch_index.to_comment(fmt)]
                            switch_body.add_statement(
                                SimpleStatement(
                                    f"{clbl}:", comments=comments, indent=-1
                                )
                            )
                        if (
                            isinstance(case, ReturnNode)
                            and not case.block.is_safeguard
                            and not get_block_info(case).statements_to_write()
                        ):
                            emit_return(context, case, switch_body)
                        else:
                            emit_goto(context, case, switch_body)
            elif (
                next_case is not None
                and next_case not in context.emitted_nodes
                and next_case is not end
                and next_case in case.postdominators
            ):
                switch_body.extend(build_flowgraph_between(context, case, next_case))
                if not switch_body.ends_in_jump():
                    switch_body.add_comment("fallthrough")
            else:
                switch_body.extend(build_flowgraph_between(context, case, end))
                if not switch_body.ends_in_jump():
                    switch_body.add_statement(SimpleStatement("break;", is_jump=True))
    finally:
        context.switch_stack.pop()
        context.loop_stack.pop()
    return SwitchStatement(jump, switch_body, switch_index)


def build_switch_between(
    context: Context,
    switch: SwitchNode,
    default: Optional[Node],
    end: Node,
) -> SwitchStatement:
    """
    Output the subgraph between `switch` and `end`, but not including `end`.
    The returned SwitchStatement starts with the jump to the switch's value.
    This is only used for single jump table switches; not irregular switches.
    """
    switch_cases = switch.cases[:]
    if default is end:
        default = None
    elif default is not None:
        switch_cases.append(default)

    jump = get_block_info(switch).switch_control
    assert jump is not None

    switch_index = add_labels_for_switch(
        context,
        switch,
        jump.control_expr.type,
        cases=list(enumerate(switch.cases, start=jump.offset)),
        default_node=default,
    )

    return build_switch_statement(context, jump, switch_cases, switch_index, end)


def _is_early_return_subgraph(node: Node, stop_set: Set[Node], terminal: Node) -> bool:
    """Return True if all paths from `node` hit a ReturnNode without reaching `stop_set` or looping."""
    if node == terminal or node in stop_set or node.loop is not None:
        return False
    if terminal not in node.postdominators:
        return False
    visited: Set[Node] = {node}
    stack: List[Node] = [node]
    saw_ret = False
    while stack:
        cur = stack.pop()
        if isinstance(cur, ReturnNode):
            saw_ret = True
            continue
        if cur == terminal:
            continue
        for ch in cur.children():
            if ch in stop_set or ch.loop is not None:
                return False
            if ch != terminal and ch not in visited:
                visited.add(ch)
                stack.append(ch)
    return saw_ret


def _always_reaches_or_early_returns(
    node: Node,
    target: Node,
    loop_nodes: Set[Node],
    terminal: Node,
    brk_tgt: Optional[Node] = None,
) -> bool:
    """Return True if every path from `node` reaches `target` or exits via an early-return DAG or loop break."""
    if node == target:
        return True
    if brk_tgt is not None and node == brk_tgt:
        return True
    if node == terminal:
        return False
    stop = loop_nodes | {target} | ({brk_tgt} if brk_tgt is not None else set())
    visited: Set[Node] = {node}
    stack: List[Node] = [node]
    reached_target = False
    while stack:
        cur = stack.pop()
        for ch in cur.children():
            if ch == target:
                reached_target = True
                continue
            if brk_tgt is not None and ch == brk_tgt:
                reached_target = True
                continue
            if ch in loop_nodes and ch not in visited and ch != node:
                visited.add(ch)
                stack.append(ch)
            elif ch not in loop_nodes:
                if not _is_early_return_subgraph(ch, stop, terminal):
                    return False
    return reached_target


def detect_loop(
    context: Context, start: Node, end: Node
) -> Optional[Tuple[DoWhileLoop, Node]]:
    assert start.loop

    # Find the condition for the do-while, if it exists
    condition: Optional[Condition] = None
    new_end: Optional[Node] = None
    exit_target: Node = end
    used_early_ret_fallback = False
    for node in start.loop.backedges:
        if (
            node in start.postdominators
            and isinstance(node, ConditionalNode)
            and node.fallthrough_edge == end
        ):
            block_info = get_block_info(node)
            assert block_info.branch_condition is not None
            condition = block_info.branch_condition
            new_end = node
            exit_target = end
            break

    if not condition and len(start.loop.backedges) == 1:
        back_node = next(iter(start.loop.backedges))
        terminal = context.flow_graph.terminal_node()
        if (
            isinstance(back_node, ConditionalNode)
            and back_node.conditional_edge == start
            and back_node.fallthrough_edge not in start.loop.nodes
        ):
            cand_exit = back_node.fallthrough_edge
            if end in cand_exit.postdominators:
                stop_ex = set(start.loop.nodes) | {cand_exit}
                all_exits_ok = True
                for u in start.loop.nodes:
                    for v in u.children():
                        if v in start.loop.nodes:
                            continue
                        if u is back_node and v is cand_exit:
                            continue
                        if (
                            context.fmt.valid_syntax
                            and context.options.target.compiler
                            == Target.CompilerEnum.GCC
                            and v is cand_exit
                        ):
                            continue
                        if not _is_early_return_subgraph(v, stop_ex, terminal):
                            all_exits_ok = False
                            break
                    if not all_exits_ok:
                        break
                # Confirm backward reachability from back_node reaches start and all loop nodes can reach back_node
                can_reach_back: Set[Node] = {back_node}
                changed = True
                while changed:
                    changed = False
                    for u in start.loop.nodes:
                        if u not in can_reach_back and any(
                            v in can_reach_back
                            for v in u.children()
                            if v in start.loop.nodes
                        ):
                            can_reach_back.add(u)
                            changed = True
                if (
                    all_exits_ok
                    and start in can_reach_back
                    and can_reach_back == start.loop.nodes
                ):
                    block_info = get_block_info(back_node)
                    assert block_info.branch_condition is not None
                    condition = block_info.branch_condition
                    new_end = back_node
                    exit_target = cand_exit
                    used_early_ret_fallback = True
        elif (
            context.fmt.valid_syntax
            and context.options.target.compiler == Target.CompilerEnum.GCC
            and isinstance(back_node, BasicNode)
            and back_node.successor == start
        ):
            non_ret_exits: Set[Node] = set()
            exits_valid = True
            for u in start.loop.nodes:
                for v in u.children():
                    if v in start.loop.nodes:
                        continue
                    if v != end and _is_early_return_subgraph(
                        v, set(start.loop.nodes), terminal
                    ):
                        continue
                    non_ret_exits.add(v)
            if len(non_ret_exits) == 1:
                cand_exit = next(iter(non_ret_exits))
                if end in cand_exit.postdominators:
                    can_progress: Set[Node] = {back_node}
                    changed = True
                    while changed:
                        changed = False
                        for u in start.loop.nodes:
                            if u not in can_progress and any(
                                (v in can_progress and v in start.loop.nodes)
                                or v == cand_exit
                                or _is_early_return_subgraph(
                                    v, set(start.loop.nodes), terminal
                                )
                                for v in u.children()
                            ):
                                can_progress.add(u)
                                changed = True
                    if (
                        exits_valid
                        and start in can_progress
                        and can_progress == start.loop.nodes
                    ):
                        condition = ExprCondition(Literal(1), Type.boolean())
                        new_end = back_node
                        exit_target = cand_exit
                        used_early_ret_fallback = True

    if not condition or new_end is None:
        return None

    is_empty_latch = (
        isinstance(new_end, ConditionalNode)
        and not get_block_info(new_end).statements_to_write()
    )
    cont_tgt: Optional[Node] = new_end if is_empty_latch else None
    if used_early_ret_fallback:
        saved_is_void = context.is_void
        saved_switches = dict(context.switch_nodes)
        saved_cases = defaultdict(
            list, {k: list(v) for k, v in context.case_nodes.items()}
        )
        saved_gotos = set(context.goto_nodes)
        saved_emitted = set(context.emitted_nodes)
        saved_warned = context.has_warned
        context.loop_stack.append((cont_tgt, exit_target))
        try:
            loop_body = build_flowgraph_between(
                context,
                start,
                new_end,
                skip_loop_detection=True,
            )
            emit_node(context, new_end, loop_body)
        except AssertionError:
            context.is_void = saved_is_void
            context.switch_nodes = saved_switches
            context.case_nodes = saved_cases
            context.goto_nodes = saved_gotos
            context.emitted_nodes = saved_emitted
            context.has_warned = saved_warned
            return None
        finally:
            context.loop_stack.pop()
    else:
        context.loop_stack.append((cont_tgt, exit_target))
        try:
            loop_body = build_flowgraph_between(
                context,
                start,
                new_end,
                skip_loop_detection=True,
            )
            emit_node(context, new_end, loop_body)
        finally:
            context.loop_stack.pop()

    return DoWhileLoop(loop_body, condition), exit_target


def build_flowgraph_between(
    context: Context, start: Node, end: Node, skip_loop_detection: bool = False
) -> Body:
    """
    Output a section of a flow graph that has already been translated to our
    symbolic AST. All nodes between start and end, including start but NOT end,
    will be printed out using if-else statements and block info.

    `skip_loop_detection` is used to prevent infinite recursion, since (in the
    case of loops) this function can be recursively called by itself (via
    `detect_loop`) with the same `start` argument.
    """
    curr_start: Node = start
    body = Body(print_node_comment=context.options.debug)

    # We will split this graph into subgraphs, where the entrance and exit nodes
    # of that subgraph are at the same indentation level. "curr_start" will
    # iterate through these nodes by taking the immediate postdominators,
    # which are commonly referred to as articulation nodes.
    while curr_start != end:
        assert not isinstance(curr_start, TerminalNode)

        if (
            not skip_loop_detection
            and curr_start.loop
            and curr_start not in context.emitted_nodes
        ):
            # Find the immediate postdominator to the whole loop,
            # i.e. the first node outside the loop body
            imm_pdom: Node = curr_start
            while imm_pdom in curr_start.loop.nodes:
                assert imm_pdom.immediate_postdominator is not None
                imm_pdom = imm_pdom.immediate_postdominator

            # Construct the do-while loop
            loop_res = detect_loop(context, curr_start, imm_pdom)
            if loop_res is not None:
                do_while_loop, next_after_loop = loop_res
                body.add_do_while_loop(do_while_loop)

                # Move on.
                curr_start = next_after_loop
                continue

        # If the current node has already been emitted and is equivalent to
        # goto'ing the end node, we don't need to emit anything else. This
        # avoids jumping to an empty node (or another jump) at the end of a
        # block, like `{ block_N: break; ... goto block_N; }`
        if curr_start in context.emitted_nodes and is_empty_goto(curr_start, end):
            break

        # Write the current node, or a goto, to the body
        if not emit_node(context, curr_start, body):
            # If the node was already witten, emit_node will use a goto
            # and return False. After the jump, there control flow will
            # continue from there (hopefully hitting `end`!)
            break

        if curr_start.emit_goto:
            # If we have decided to emit a goto here, then we should just fall
            # through to the next node by index, after writing a goto.
            emit_goto(context, curr_start, body)

            # Advance to the next node in block order. This may skip over
            # unreachable blocks -- hopefully none too important.
            index = context.flow_graph.nodes.index(curr_start)
            fallthrough = context.flow_graph.nodes[index + 1]
            if isinstance(curr_start, ConditionalNode):
                assert fallthrough == curr_start.fallthrough_edge
            curr_start = fallthrough
            continue

        # The interval to process is [curr_start, curr_start.immediate_postdominator)
        curr_end = curr_start.immediate_postdominator
        assert curr_end is not None

        terminal = context.flow_graph.terminal_node()
        loop_nodes_ctx = start.loop.nodes if start.loop else set()
        brk_tgt: Optional[Node] = (
            context.loop_stack[-1][1]
            if (
                context.fmt.valid_syntax
                and context.options.target.compiler == Target.CompilerEnum.GCC
                and context.loop_stack
            )
            else None
        )
        if (
            brk_tgt is not None
            and isinstance(curr_start, ConditionalNode)
            and end != terminal
            and end not in curr_start.postdominators
        ):
            c_edge = curr_start.conditional_edge
            f_edge = curr_start.fallthrough_edge
            if c_edge == brk_tgt and f_edge in loop_nodes_ctx:
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                brk_body = Body(print_node_comment=context.options.debug)
                brk_body.add_statement(SimpleStatement("break;", is_jump=True))
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition, brk_body, None)
                )
                curr_start = f_edge
                continue
            if f_edge == brk_tgt and c_edge in loop_nodes_ctx:
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                brk_body = Body(print_node_comment=context.options.debug)
                brk_body.add_statement(SimpleStatement("break;", is_jump=True))
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition.negated(), brk_body, None)
                )
                curr_start = c_edge
                continue

        if (
            isinstance(curr_start, ConditionalNode)
            and end != terminal
            and end not in curr_start.postdominators
            and (
                curr_end == terminal
                or (brk_tgt is not None and curr_end == brk_tgt)
                or _is_early_return_subgraph(curr_end, {end} | loop_nodes_ctx, terminal)
            )
        ):
            c_edge = curr_start.conditional_edge
            f_edge = curr_start.fallthrough_edge
            if _is_early_return_subgraph(
                c_edge, {end, f_edge} | loop_nodes_ctx, terminal
            ) and (
                end in f_edge.postdominators
                or (
                    loop_nodes_ctx
                    and _always_reaches_or_early_returns(
                        f_edge, end, loop_nodes_ctx, terminal, brk_tgt
                    )
                )
            ):
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                ret_body = build_flowgraph_between(context, c_edge, terminal)
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition, ret_body, None)
                )
                curr_start = f_edge
                continue
            if _is_early_return_subgraph(
                f_edge, {end, c_edge} | loop_nodes_ctx, terminal
            ) and (
                end in c_edge.postdominators
                or (
                    loop_nodes_ctx
                    and _always_reaches_or_early_returns(
                        c_edge, end, loop_nodes_ctx, terminal, brk_tgt
                    )
                )
            ):
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                ret_body = build_flowgraph_between(context, f_edge, terminal)
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition.negated(), ret_body, None)
                )
                curr_start = c_edge
                continue
            if (
                loop_nodes_ctx
                and f_edge in loop_nodes_ctx
                and f_edge != c_edge
                and (
                    end == f_edge
                    or end in f_edge.postdominators
                    or _always_reaches_or_early_returns(
                        f_edge, end, loop_nodes_ctx, terminal, brk_tgt
                    )
                )
                and _always_reaches_or_early_returns(
                    c_edge, f_edge, loop_nodes_ctx, terminal, brk_tgt
                )
            ):
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                if_body = build_flowgraph_between(context, c_edge, f_edge)
                body.add_if_else(IfElseStatement(binfo.branch_condition, if_body, None))
                curr_start = f_edge
                continue
            if (
                loop_nodes_ctx
                and c_edge in loop_nodes_ctx
                and c_edge != f_edge
                and (
                    end == c_edge
                    or end in c_edge.postdominators
                    or _always_reaches_or_early_returns(
                        c_edge, end, loop_nodes_ctx, terminal, brk_tgt
                    )
                )
                and _always_reaches_or_early_returns(
                    f_edge, c_edge, loop_nodes_ctx, terminal, brk_tgt
                )
            ):
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                if_body = build_flowgraph_between(context, f_edge, c_edge)
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition.negated(), if_body, None)
                )
                curr_start = c_edge
                continue
            if (
                loop_nodes_ctx
                and c_edge != end
                and f_edge != end
                and _always_reaches_or_early_returns(
                    c_edge, end, loop_nodes_ctx, terminal, brk_tgt
                )
                and _always_reaches_or_early_returns(
                    f_edge, end, loop_nodes_ctx, terminal, brk_tgt
                )
            ):
                binfo = get_block_info(curr_start)
                assert binfo.branch_condition is not None
                if_body = build_flowgraph_between(context, c_edge, end)
                else_body = build_flowgraph_between(context, f_edge, end)
                body.add_if_else(
                    IfElseStatement(binfo.branch_condition, if_body, else_body)
                )
                curr_start = end
                continue

        # For nodes with branches, curr_end is not a direct successor of curr_start

        irregular_switch: Optional[SwitchStatement] = None
        if context.options.switch_detection:
            irregular_switch = try_build_irregular_switch(context, curr_start, curr_end)

        if irregular_switch is not None:
            body.add_switch(irregular_switch)
        elif switch_guard_expr(curr_start) is not None:
            # curr_start is a ConditionalNode that falls through to a SwitchNode,
            # where the condition checks that the switch's control expression is
            # within the jump table bounds.
            # We can combine the if+switch into just a single switch block.
            assert isinstance(
                curr_start, ConditionalNode
            ), "checked by switch_guard_expr"
            switch_node = curr_start.fallthrough_edge
            assert isinstance(switch_node, SwitchNode), "checked by switch_guard_expr"
            default_node = curr_start.conditional_edge
            # switch_guard_expr checked that switch_node has no statements to write,
            # so it is OK to mark it as emitted
            context.emitted_nodes.add(switch_node)
            if curr_end is switch_node:
                curr_end = switch_node.immediate_postdominator
                assert curr_end in curr_start.postdominators
            body.add_switch(
                build_switch_between(context, switch_node, default_node, curr_end)
            )
        elif isinstance(curr_start, SwitchNode):
            body.add_switch(build_switch_between(context, curr_start, None, curr_end))
        elif isinstance(curr_start, ConditionalNode):
            body.add_if_else(build_conditional_subgraph(context, curr_start, curr_end))
        elif (
            isinstance(curr_start, BasicNode) and curr_start.fake_successor == curr_end
        ):
            curr_end = curr_start.successor
        else:
            # No branch, but double check that we didn't skip any nodes.
            # If the check fails, then the immediate_postdominator computation was wrong
            assert curr_start.children() == [curr_end], (
                f"While emitting flowgraph between {start.name()}:{end.name()}, "
                f"skipped nodes while stepping from {curr_start.name()} to {curr_end.name()}."
            )

        # Move on.
        curr_start = curr_end
    return body


def build_naive(context: Context, nodes: List[Node]) -> Body:
    """Naive procedure for generating output with only gotos for control flow.

    Used for --gotos-only, when the regular if_statements code fails."""

    body = Body(print_node_comment=context.options.debug)

    def emit_goto_or_early_return(node: Node, body: Body) -> None:
        if isinstance(node, ReturnNode) and not node.is_real():
            emit_node(context, node, body)
        else:
            emit_goto(context, node, body)

    def emit_successor(node: Node, cur_index: int) -> None:
        if (
            cur_index + 1 < len(nodes)
            and nodes[cur_index + 1] == node
            and not (isinstance(node, ReturnNode) and not node.is_real())
        ):
            # Fallthrough is fine
            return
        emit_goto_or_early_return(node, body)

    for i, node in enumerate(nodes):
        if isinstance(node, ReturnNode):
            # Do not emit duplicated (non-real) return nodes; they don't have
            # a well-defined position, so we emit them next to where they are
            # jumped to instead.
            if node.is_real():
                emit_node(context, node, body)
        elif isinstance(node, BasicNode):
            emit_node(context, node, body)
            emit_successor(node.successor, i)
        elif isinstance(node, SwitchNode):
            jump = get_block_info(node).switch_control
            assert jump is not None
            index = add_labels_for_switch(
                context,
                node,
                jump.control_expr.type,
                cases=list(enumerate(node.cases, start=jump.offset)),
                default_node=None,
            )
            emit_node(context, node, body)
            body.add_switch(
                SwitchStatement(
                    jump=jump,
                    body=Body(print_node_comment=False),
                    index=index,
                )
            )
        elif isinstance(node, ConditionalNode):
            emit_node(context, node, body)
            if_body = Body(print_node_comment=True)
            emit_goto_or_early_return(node.conditional_edge, if_body)
            block_info = get_block_info(node)
            assert block_info.branch_condition is not None
            body.add_if_else(
                IfElseStatement(
                    block_info.branch_condition,
                    if_body=if_body,
                    else_body=None,
                )
            )
            emit_successor(node.fallthrough_edge, i)
        else:
            assert isinstance(node, TerminalNode)

    return body


def _literal_f_val(expr: Expression) -> Optional[float]:
    e = early_unwrap(expr)
    if isinstance(e, Literal):
        val = e.value
        if val in (0x4F000000, 0x41E0000000000000):
            return 2147483648.0
        if val in (0x4F800000, 0x41F0000000000000):
            return 4294967296.0
        if e.type.is_float():
            bits_sz = e.type.get_size_bits()
            if bits_sz == 64:
                f = struct.unpack(">d", struct.pack(">Q", val & 0xFFFFFFFFFFFFFFFF))[0]
            else:
                f = struct.unpack(">f", struct.pack(">I", val & 0xFFFFFFFF))[0]
            if f in (2147483648.0, 4294967296.0):
                return float(f)
        return None
    gsym: Optional[GlobalSymbol] = None
    off = 0
    if isinstance(e, GlobalSymbol):
        gsym = e
    elif isinstance(e, StructAccess):
        sv = early_unwrap(e.struct_var)
        if isinstance(sv, AddressOf) and isinstance(sv.expr, GlobalSymbol):
            gsym = sv.expr
            off = e.offset
    if gsym is not None and gsym.asm_data_entry is not None:
        raw = b"".join(x for x in gsym.asm_data_entry.data if isinstance(x, bytes))
        if off + 4 <= len(raw):
            w32 = int.from_bytes(raw[off : off + 4], "big")
            if w32 == 0x4F000000:
                return 2147483648.0
            if w32 == 0x4F800000:
                return 4294967296.0
        if off + 8 <= len(raw):
            w64 = int.from_bytes(raw[off : off + 8], "big")
            if w64 == 0x41E0000000000000:
                return 2147483648.0
            if w64 == 0x41F0000000000000:
                return 4294967296.0
    return None


def _extract_single_assign(
    b: Body, context: Context
) -> Optional[Tuple[str, object, Expression, SimpleStatement]]:
    for st in b.statements:
        if isinstance(st, LabelStatement) and (
            st.node in context.goto_nodes or st.node in context.case_nodes
        ):
            return None
    wr = [st for st in b.statements if st.should_write()]
    if len(wr) != 1 or not isinstance(wr[0], SimpleStatement):
        return None
    ct = wr[0].contents
    if isinstance(ct, StoreStmt):
        return ("store", ct.dest, ct.source, wr[0])
    if isinstance(ct, SetNaivePhiStmt):
        return ("phi", ct.phi, ct.expr, wr[0])
    if isinstance(ct, EvalOnceStmt):
        e = ct.expr
        if not (e.emit_exactly_once and not e.is_used) and e.var.is_emitted:
            return ("eval", e.var, e.wrapped_expr, wr[0])
    return None


def _same_assign_dest(k1: str, d1: object, k2: str, d2: object) -> bool:
    if k1 != k2:
        return False
    if d1 == d2:
        return True
    if k1 == "store" and isinstance(d1, StructAccess) and isinstance(d2, StructAccess):
        return (
            d1.offset == d2.offset
            and d1.target_size == d2.target_size
            and early_unwrap(d1.struct_var) == early_unwrap(d2.struct_var)
        )
    return False


def _strip_trunc_int_cast(
    expr: Expression,
) -> Tuple[Expression, Optional[Tuple[str, object]]]:
    u = late_unwrap(expr)
    if isinstance(u, Cast) and u.type.is_int() and u.type.get_size_bits() in (8, 16):
        return (u.expr, ("cast", u.type))
    if (
        isinstance(u, BinaryOp)
        and u.op == "&"
        and isinstance((mask := early_unwrap_ints(u.right)), Literal)
        and mask.value in (0xFF, 0xFFFF)
    ):
        return (u.left, ("mask", mask.value))
    return (expr, None)


def _match_ftu_cond(cond: Condition) -> Optional[Tuple[Expression, bool]]:
    c = simplify_condition(cond)
    flip = False
    while isinstance(c, UnaryOp) and c.op == "!":
        flip = not flip
        c = simplify_condition(c.expr)
    if not isinstance(c, BinaryOp):
        return None
    lv, rv = _literal_f_val(c.left), _literal_f_val(c.right)
    if c.op == ">=" and rv == 2147483648.0:
        return (c.left, not flip)
    if c.op == "<" and rv == 2147483648.0:
        return (c.left, flip)
    if c.op == "<=" and lv == 2147483648.0:
        return (c.right, not flip)
    if c.op == ">" and lv == 2147483648.0:
        return (c.right, flip)
    return None


def _match_utf_cond(cond: Condition) -> Optional[Tuple[Expression, bool]]:
    c = simplify_condition(cond)
    flip = False
    while isinstance(c, UnaryOp) and c.op == "!":
        flip = not flip
        c = simplify_condition(c.expr)
    if not isinstance(c, BinaryOp):
        return None
    if c.op == "<" and early_unwrap_ints(c.right) == Literal(0):
        return (c.left, not flip)
    if c.op == ">=" and early_unwrap_ints(c.right) == Literal(0):
        return (c.left, flip)
    if c.op == ">" and early_unwrap_ints(c.left) == Literal(0):
        return (c.right, not flip)
    if c.op == "<=" and early_unwrap_ints(c.left) == Literal(0):
        return (c.right, flip)
    return None


def _target_identity(target: object) -> Optional[int]:
    uw = early_unwrap(target) if isinstance(target, Expression) else target
    if isinstance(uw, NaivePhiExpr):
        return id(uw.replacement_expr if uw.replacement_expr is not None else uw)
    if isinstance(uw, PlannedPhiExpr):
        return id(uw.var)
    if isinstance(uw, EvalOnceExpr):
        return id(uw.var)
    if uw is not None:
        return id(uw)
    return None


def _collect_sign_bit_var_ids(body: Body) -> Set[int]:
    """Return ids of vars/phis assigned solely 0x80000000 across `body`."""
    assigns: DefaultDict[int, List[bool]] = defaultdict(list)

    def _walk(b: Body) -> None:
        for s in b.statements:
            if isinstance(s, SimpleStatement) and s.contents is not None:
                c = s.contents
                if isinstance(c, SetNaivePhiStmt):
                    k = _target_identity(c.phi)
                    v = early_unwrap_ints(c.expr)
                    if k is not None:
                        assigns[k].append(
                            isinstance(v, Literal)
                            and (v.value & 0xFFFFFFFF) == 0x80000000
                        )
                elif isinstance(c, EvalOnceStmt):
                    v = early_unwrap_ints(c.expr.wrapped_expr)
                    assigns[id(c.expr.var)].append(
                        isinstance(v, Literal) and (v.value & 0xFFFFFFFF) == 0x80000000
                    )
                elif isinstance(c, StoreStmt) and isinstance(c.dest, PlannedPhiExpr):
                    v = early_unwrap_ints(c.source)
                    assigns[id(c.dest.var)].append(
                        isinstance(v, Literal) and (v.value & 0xFFFFFFFF) == 0x80000000
                    )
            elif isinstance(s, IfElseStatement):
                _walk(s.if_body)
                if s.else_body is not None:
                    _walk(s.else_body)
            elif isinstance(s, (DoWhileLoop, SwitchStatement)):
                _walk(s.body)

    _walk(body)
    return {k for k, flags in assigns.items() if flags and all(flags)}


def _is_sign_bit_expr(expr: Expression, sign_bit_ids: Set[int]) -> bool:
    u = early_unwrap_ints(expr)
    if isinstance(u, Literal) and (u.value & 0xFFFFFFFF) == 0x80000000:
        return True
    lu = late_unwrap(expr)
    tid = _target_identity(lu)
    if tid is not None and tid in sign_bit_ids:
        return True
    tid2 = _target_identity(u)
    return tid2 is not None and tid2 in sign_bit_ids


def _unwrap_assign(
    stmt: Statement,
) -> Optional[Tuple[str, object, Expression, SimpleStatement]]:
    if not isinstance(stmt, SimpleStatement):
        return None
    ct = stmt.contents
    if isinstance(ct, StoreStmt):
        return ("store", ct.dest, ct.source, stmt)
    if isinstance(ct, SetNaivePhiStmt):
        return ("phi", ct.phi, ct.expr, stmt)
    if isinstance(ct, EvalOnceStmt):
        e = ct.expr
        if not (e.emit_exactly_once and not e.is_used) and e.var.is_emitted:
            return ("eval", e.var, e.wrapped_expr, stmt)
    return None


def _same_simple_stmt(s1: Statement, s2: Statement) -> bool:
    a1 = _unwrap_assign(s1)
    a2 = _unwrap_assign(s2)
    if a1 is None or a2 is None or not _same_assign_dest(a1[0], a1[1], a2[0], a2[1]):
        return False
    return early_unwrap(a1[2]) == early_unwrap(a2[2])


def _collapse_ftu_pair(
    x_cond: Expression,
    hi_rhs: Expression,
    lo_rhs: Expression,
    sign_bit_ids: Set[int],
) -> Optional[Expression]:
    hi_inner, hi_ot = _strip_trunc_int_cast(hi_rhs)
    lo_inner, lo_ot = _strip_trunc_int_cast(lo_rhs)
    if (hi_ot is None) != (lo_ot is None):
        return None
    if lo_ot is not None and hi_ot is not None:
        if lo_ot[0] != hi_ot[0]:
            return None
        if lo_ot[0] == "cast":
            lt: Type = lo_ot[1]  # type: ignore[assignment]
            ht: Type = hi_ot[1]  # type: ignore[assignment]
            if (
                lt.get_size_bits() != ht.get_size_bits()
                or lt.is_unsigned() != ht.is_unsigned()
            ):
                return None
        elif lo_ot[1] != hi_ot[1]:
            return None

    lo_u = early_unwrap(lo_inner)
    if not (isinstance(lo_u, Cast) and not lo_u.reinterpret and lo_u.type.is_int()):
        return None
    if early_unwrap_ints(lo_u.expr) != early_unwrap_ints(x_cond):
        return None

    hi_u = early_unwrap(hi_inner)
    if not (isinstance(hi_u, BinaryOp) and hi_u.op == "|"):
        return None
    if _is_sign_bit_expr(hi_u.left, sign_bit_ids):
        sub_cast = early_unwrap(hi_u.right)
    elif _is_sign_bit_expr(hi_u.right, sign_bit_ids):
        sub_cast = early_unwrap(hi_u.left)
    else:
        return None
    if not (
        isinstance(sub_cast, Cast)
        and not sub_cast.reinterpret
        and sub_cast.type.is_int()
    ):
        return None
    sub_e = early_unwrap(sub_cast.expr)
    if not (isinstance(sub_e, BinaryOp) and sub_e.op == "-"):
        return None
    if (
        early_unwrap_ints(sub_e.left) != early_unwrap_ints(x_cond)
        or _literal_f_val(sub_e.right) != 2147483648.0
    ):
        return None

    x_keep = late_unwrap(lo_u.expr)
    out_expr: Expression = Cast(
        expr=x_keep, type=Type.u32(), reinterpret=False, silent=False
    )
    if lo_ot is not None:
        if lo_ot[0] == "cast":
            assert isinstance(lo_ot[1], Type)
            out_expr = Cast(
                expr=out_expr, type=lo_ot[1], reinterpret=True, silent=False
            )
        else:
            assert isinstance(lo_ot[1], int)
            out_expr = BinaryOp.int(left=out_expr, op="&", right=Literal(lo_ot[1]))
    return out_expr


def _collapse_utf_pair(
    x_cond: Expression, lt_rhs: Expression, ge_rhs: Expression
) -> Optional[Expression]:
    ge_u = early_unwrap(ge_rhs)
    if not (isinstance(ge_u, Cast) and not ge_u.reinterpret and ge_u.type.is_float()):
        return None
    if early_unwrap_ints(ge_u.expr) != early_unwrap_ints(x_cond):
        return None

    lt_u = early_unwrap(lt_rhs)
    if not (isinstance(lt_u, BinaryOp) and lt_u.op == "+"):
        return None
    if _literal_f_val(lt_u.left) == 4294967296.0:
        lt_cast = early_unwrap(lt_u.right)
    elif _literal_f_val(lt_u.right) == 4294967296.0:
        lt_cast = early_unwrap(lt_u.left)
    else:
        return None
    if not (
        isinstance(lt_cast, Cast)
        and not lt_cast.reinterpret
        and lt_cast.type.is_float()
    ):
        return None
    if early_unwrap_ints(lt_cast.expr) != early_unwrap_ints(x_cond):
        return None

    x_keep = late_unwrap(ge_u.expr)
    return Cast(
        expr=Cast(expr=x_keep, type=Type.u32(), reinterpret=True, silent=False),
        type=ge_u.type,
        reinterpret=False,
        silent=False,
    )


def _collapse_gcc_ftu_utf_ifs(
    body: Body, context: Context, sign_bit_ids: Optional[Set[int]] = None
) -> None:
    if sign_bit_ids is None:
        sign_bit_ids = _collect_sign_bit_var_ids(body)
    new_stmts: List[Statement] = []
    for st in body.statements:
        if isinstance(st, IfElseStatement):
            _collapse_gcc_ftu_utf_ifs(st.if_body, context, sign_bit_ids)
            if st.else_body is not None:
                _collapse_gcc_ftu_utf_ifs(st.else_body, context, sign_bit_ids)
                no_labels = not any(
                    isinstance(s, LabelStatement)
                    and (s.node in context.goto_nodes or s.node in context.case_nodes)
                    for b_chk in (st.if_body, st.else_body)
                    for s in b_chk.statements
                )
                wr1 = [s for s in st.if_body.statements if s.should_write()]
                wr2 = [s for s in st.else_body.statements if s.should_write()]
                if no_labels and wr1 and len(wr1) == len(wr2):
                    pref: List[Statement] = []
                    suff: List[Statement] = []
                    lo_i = 0
                    hi_i = len(wr1) - 1
                    while lo_i < hi_i and _same_simple_stmt(wr1[lo_i], wr2[lo_i]):
                        pref.append(wr1[lo_i])
                        lo_i += 1
                    while hi_i > lo_i and _same_simple_stmt(wr1[hi_i], wr2[hi_i]):
                        suff.insert(0, wr1[hi_i])
                        hi_i -= 1
                    if lo_i == hi_i:
                        a1 = _unwrap_assign(wr1[lo_i])
                        a2 = _unwrap_assign(wr2[lo_i])
                        if (
                            a1 is not None
                            and a2 is not None
                            and _same_assign_dest(a1[0], a1[1], a2[0], a2[1])
                        ):
                            kind, dest, src1, _ = a1
                            src2 = a2[2]
                            collapsed: Optional[Expression] = None
                            ftu_c = _match_ftu_cond(st.condition)
                            if ftu_c is not None:
                                x_cond, true_is_hi = ftu_c
                                hi_src, lo_src = (
                                    (src1, src2) if true_is_hi else (src2, src1)
                                )
                                collapsed = _collapse_ftu_pair(
                                    x_cond, hi_src, lo_src, sign_bit_ids
                                )
                            else:
                                utf_c = _match_utf_cond(st.condition)
                                if utf_c is not None:
                                    x_cond, true_is_lt = utf_c
                                    lt_src, ge_src = (
                                        (src1, src2) if true_is_lt else (src2, src1)
                                    )
                                    collapsed = _collapse_utf_pair(
                                        x_cond, lt_src, ge_src
                                    )
                            if collapsed is not None:
                                if kind == "store":
                                    new_tr: TrStatement = StoreStmt(source=collapsed, dest=dest)  # type: ignore[arg-type]
                                elif kind == "phi":
                                    new_tr = SetNaivePhiStmt(phi=dest, expr=collapsed)  # type: ignore[arg-type]
                                else:
                                    orig_ct = a1[3].contents
                                    assert isinstance(orig_ct, EvalOnceStmt)
                                    new_tr = EvalOnceStmt(
                                        replace(
                                            orig_ct.expr,
                                            wrapped_expr=collapsed,
                                            type=collapsed.type,
                                        )
                                    )
                                new_stmts.extend(pref)
                                new_stmts.append(SimpleStatement(new_tr))
                                new_stmts.extend(suff)
                                continue
        elif isinstance(st, (DoWhileLoop, SwitchStatement)):
            _collapse_gcc_ftu_utf_ifs(st.body, context, sign_bit_ids)
        new_stmts.append(st)
    body.statements = new_stmts


def _prune_unused_goto_nodes(body: Body, context: Context) -> None:
    """Prune any `goto_nodes` no longer targeted by any surviving `goto` statement."""
    used_labels: Set[str] = set()

    def _collect_gotos(b: Body) -> None:
        for s in b.statements:
            if (
                isinstance(s, SimpleStatement)
                and s.should_write()
                and isinstance(s.contents, str)
                and s.contents.startswith("goto ")
                and s.contents.endswith(";")
            ):
                used_labels.add(s.contents[5:-1])
            elif isinstance(s, IfElseStatement):
                _collect_gotos(s.if_body)
                if s.else_body is not None:
                    _collect_gotos(s.else_body)
            elif isinstance(s, (DoWhileLoop, SwitchStatement)):
                _collect_gotos(s.body)

    _collect_gotos(body)
    context.goto_nodes = {
        n for n in context.goto_nodes if label_for_node(context, n) in used_labels
    }


def _count_gotos(b: Body) -> Counter[str]:
    counts: Counter[str] = Counter()
    for s in b.statements:
        if (
            isinstance(s, SimpleStatement)
            and s.should_write()
            and isinstance(s.contents, str)
            and s.contents.startswith("goto ")
            and s.contents.endswith(";")
        ):
            counts[s.contents[5:-1]] += 1
        elif isinstance(s, IfElseStatement):
            counts.update(_count_gotos(s.if_body))
            if s.else_body is not None:
                counts.update(_count_gotos(s.else_body))
        elif isinstance(s, (DoWhileLoop, SwitchStatement)):
            counts.update(_count_gotos(s.body))
    return counts


def _has_live_label(b: Body, context: Context) -> bool:
    for st in b.statements:
        if isinstance(st, LabelStatement) and (
            st.node in context.goto_nodes or st.node in context.case_nodes
        ):
            return True
        if isinstance(st, IfElseStatement):
            if _has_live_label(st.if_body, context):
                return True
            if st.else_body is not None and _has_live_label(st.else_body, context):
                return True
        elif isinstance(st, (DoWhileLoop, SwitchStatement)):
            if _has_live_label(st.body, context):
                return True
    return False


def _leading_goto_labels(b: Body, context: Context) -> Tuple[List[str], int]:
    labels: List[str] = []
    cut = 0
    for idx, st in enumerate(b.statements):
        if isinstance(st, LabelStatement):
            if st.node in context.case_nodes:
                return ([], 0)
            if st.node in context.goto_nodes:
                labels.append(label_for_node(context, st.node))
            cut = idx + 1
            continue
        if not st.should_write():
            continue
        break
    return (labels, cut)


def _contains_comma_cond(cond: Expression) -> bool:
    if isinstance(cond, CommaConditionExpr):
        return True
    if isinstance(cond, EvalOnceExpr):
        return _contains_comma_cond(cond.wrapped_expr)
    if isinstance(cond, UnaryOp):
        return _contains_comma_cond(cond.expr)
    if isinstance(cond, BinaryOp):
        return _contains_comma_cond(cond.left) or _contains_comma_cond(cond.right)
    return False


def _combine_if_goto_results(
    c: Condition, t_res: Union[bool, Condition], e_res: Union[bool, Condition]
) -> Union[bool, Condition]:
    if t_res is True and e_res is False:
        return c
    if t_res is False and e_res is True:
        return c.negated()
    if t_res is True and e_res is True:
        return True
    if t_res is False and e_res is False:
        return False
    if t_res is True and isinstance(e_res, Condition):
        return join_conditions(c, "||", e_res)
    if isinstance(t_res, Condition) and e_res is True:
        return join_conditions(c.negated(), "||", t_res)
    if t_res is False and isinstance(e_res, Condition):
        return join_conditions(c.negated(), "&&", e_res)
    if isinstance(t_res, Condition) and e_res is False:
        return join_conditions(c, "&&", t_res)
    assert isinstance(t_res, Condition) and isinstance(e_res, Condition)
    return join_conditions(
        join_conditions(c, "&&", t_res),
        "||",
        join_conditions(c.negated(), "&&", e_res),
    )


def _extract_goto_only_cond(
    b: Body, target_labels: Set[str], context: Context
) -> Union[None, bool, Condition]:
    if _has_live_label(b, context):
        return None
    wr = [s for s in b.statements if s.should_write()]
    if not wr:
        return False
    if len(wr) == 1:
        s0 = wr[0]
        if (
            isinstance(s0, SimpleStatement)
            and s0.is_jump
            and isinstance(s0.contents, str)
            and s0.contents.startswith("goto ")
            and s0.contents.endswith(";")
        ):
            return True if s0.contents[5:-1] in target_labels else None
        if isinstance(s0, IfElseStatement):
            if _contains_comma_cond(s0.condition):
                return None
            t_res = _extract_goto_only_cond(s0.if_body, target_labels, context)
            e_res = (
                _extract_goto_only_cond(s0.else_body, target_labels, context)
                if s0.else_body is not None
                else False
            )
            if t_res is None or e_res is None:
                return None
            return _combine_if_goto_results(s0.condition, t_res, e_res)
        return None

    # Handle flat sequence `if (c1) goto L; if (c2) goto L; ...`
    acc: Optional[Condition] = None
    for st in wr[:-1]:
        if (
            not isinstance(st, IfElseStatement)
            or st.else_body is not None
            or _contains_comma_cond(st.condition)
        ):
            return None
        r_st = _extract_goto_only_cond(st.if_body, target_labels, context)
        if not isinstance(r_st, Condition) and r_st is not True:
            return None
        step_cond = (
            st.condition if r_st is True else join_conditions(st.condition, "&&", r_st)
        )
        acc = step_cond if acc is None else join_conditions(acc, "||", step_cond)

    tail_b = Body(b.print_node_comment, [wr[-1]])
    tail_res = _extract_goto_only_cond(tail_b, target_labels, context)
    if tail_res is None or tail_res is False:
        return acc
    if tail_res is True:
        return True
    assert acc is not None
    return join_conditions(acc, "||", tail_res)


def _collapse_stacked_label_or_ifs(body: Body, context: Context) -> None:
    """Fold GCC `if (...) { ... goto L; } else { L: BODY }` trees into single `||` conditions."""
    total_gotos = _count_gotos(body)

    def _walk(b: Body) -> None:
        for i, st in enumerate(b.statements):
            if isinstance(st, IfElseStatement):
                _walk(st.if_body)
                if st.else_body is not None:
                    _walk(st.else_body)
                    if _contains_comma_cond(st.condition):
                        continue
                    # Form 1: else { L1: L2: BODY }
                    lbls, cut = _leading_goto_labels(st.else_body, context)
                    if lbls and any(
                        s.should_write() for s in st.else_body.statements[cut:]
                    ):
                        lset = set(lbls)
                        in_counts = _count_gotos(st.if_body)
                        if all(in_counts[l] == total_gotos[l] for l in lset):
                            inner = _extract_goto_only_cond(st.if_body, lset, context)
                            if isinstance(inner, Condition):
                                b.statements[i] = IfElseStatement(
                                    join_conditions(
                                        st.condition.negated(), "||", inner
                                    ),
                                    Body(
                                        st.else_body.print_node_comment,
                                        list(st.else_body.statements[cut:]),
                                    ),
                                    None,
                                )
                                for l in lset:
                                    total_gotos[l] = 0
                                continue
                    # Form 2: else { if (c_else) { L1: L2: BODY } }
                    if not _leading_goto_labels(st.else_body, context)[0]:
                        inner_if = st.else_body.get_lone_if_statement()
                        if (
                            inner_if is not None
                            and inner_if.else_body is None
                            and not _contains_comma_cond(inner_if.condition)
                        ):
                            lbls2, cut2 = _leading_goto_labels(
                                inner_if.if_body, context
                            )
                            if lbls2 and any(
                                s.should_write()
                                for s in inner_if.if_body.statements[cut2:]
                            ):
                                lset2 = set(lbls2)
                                in_counts = _count_gotos(st.if_body)
                                if all(in_counts[l] == total_gotos[l] for l in lset2):
                                    inner = _extract_goto_only_cond(
                                        st.if_body, lset2, context
                                    )
                                    if isinstance(inner, Condition):
                                        new_cond = join_conditions(
                                            join_conditions(st.condition, "&&", inner),
                                            "||",
                                            join_conditions(
                                                st.condition.negated(),
                                                "&&",
                                                inner_if.condition,
                                            ),
                                        )
                                        b.statements[i] = IfElseStatement(
                                            new_cond,
                                            Body(
                                                inner_if.if_body.print_node_comment,
                                                list(
                                                    inner_if.if_body.statements[cut2:]
                                                ),
                                            ),
                                            None,
                                        )
                                        for l in lset2:
                                            total_gotos[l] = 0
                                        continue
                    # Form 3: symmetric if { L1: BODY } else { gotos to L }
                    lbls3, cut3 = _leading_goto_labels(st.if_body, context)
                    if lbls3 and any(
                        s.should_write() for s in st.if_body.statements[cut3:]
                    ):
                        lset3 = set(lbls3)
                        in_counts = _count_gotos(st.else_body)
                        if all(in_counts[l] == total_gotos[l] for l in lset3):
                            inner = _extract_goto_only_cond(
                                st.else_body, lset3, context
                            )
                            if isinstance(inner, Condition):
                                b.statements[i] = IfElseStatement(
                                    join_conditions(st.condition, "||", inner),
                                    Body(
                                        st.if_body.print_node_comment,
                                        list(st.if_body.statements[cut3:]),
                                    ),
                                    None,
                                )
                                for l in lset3:
                                    total_gotos[l] = 0
                                continue
            elif isinstance(st, (DoWhileLoop, SwitchStatement)):
                _walk(st.body)

        # Form 4: adjacent `if (c1) { ...goto L; } if (c2) { L: BODY }` -> `if ((c1 && inner) || c2) { BODY }`
        changed4 = True
        while changed4:
            changed4 = False
            wr_idxs = [k for k, s in enumerate(b.statements) if s.should_write()]
            for pos in range(len(wr_idxs) - 1):
                i0 = wr_idxs[pos]
                i1 = wr_idxs[pos + 1]
                st0 = b.statements[i0]
                st1 = b.statements[i1]
                if (
                    not isinstance(st0, IfElseStatement)
                    or st0.else_body is not None
                    or _contains_comma_cond(st0.condition)
                    or not isinstance(st1, IfElseStatement)
                    or _contains_comma_cond(st1.condition)
                ):
                    continue
                lbls4, cut4 = _leading_goto_labels(st1.if_body, context)
                if not lbls4 or not any(
                    s.should_write() for s in st1.if_body.statements[cut4:]
                ):
                    continue
                lset4 = set(lbls4)
                in_counts4 = _count_gotos(st0.if_body)
                if not all(in_counts4[l] == total_gotos[l] for l in lset4):
                    continue
                inner4 = _extract_goto_only_cond(st0.if_body, lset4, context)
                if inner4 is None or inner4 is False:
                    continue
                cond0 = (
                    st0.condition
                    if inner4 is True
                    else join_conditions(st0.condition, "&&", inner4)
                )
                new_if = IfElseStatement(
                    join_conditions(cond0, "||", st1.condition),
                    Body(
                        st1.if_body.print_node_comment,
                        list(st1.if_body.statements[cut4:]),
                    ),
                    st1.else_body,
                )
                b.statements = b.statements[:i0] + [new_if] + b.statements[i1 + 1 :]
                for l in lset4:
                    total_gotos[l] = 0
                changed4 = True
                break

    _walk(body)
    _prune_unused_goto_nodes(body, context)


def _elide_fallthrough_gotos(body: Body, context: Context) -> None:
    """Strip redundant trailing `goto L;` at the end of an if/else branch when `L:` immediately follows."""

    def _strip_tail_goto(sub: Body, lbl: str) -> None:
        for idx in range(len(sub.statements) - 1, -1, -1):
            st = sub.statements[idx]
            if not st.should_write():
                continue
            if (
                isinstance(st, SimpleStatement)
                and st.is_jump
                and not st.comments
                and st.contents == f"goto {lbl};"
            ):
                st.clear()
            elif isinstance(st, IfElseStatement):
                _strip_tail_goto(st.if_body, lbl)
                if st.else_body is not None:
                    _strip_tail_goto(st.else_body, lbl)
            break

    def _walk(b: Body) -> None:
        wr_idxs = [i for i, s in enumerate(b.statements) if s.should_write()]
        for pos, idx in enumerate(wr_idxs):
            st = b.statements[idx]
            if isinstance(st, IfElseStatement):
                _walk(st.if_body)
                if st.else_body is not None:
                    _walk(st.else_body)
                if pos + 1 < len(wr_idxs):
                    nxt = b.statements[wr_idxs[pos + 1]]
                    if (
                        isinstance(nxt, LabelStatement)
                        and nxt.node in context.goto_nodes
                    ):
                        lbl = label_for_node(context, nxt.node)
                        _strip_tail_goto(st.if_body, lbl)
                        if st.else_body is not None:
                            _strip_tail_goto(st.else_body, lbl)
            elif isinstance(st, (DoWhileLoop, SwitchStatement)):
                _walk(st.body)

    _walk(body)
    _prune_unused_goto_nodes(body, context)


def _collapse_phi_return_pairs(body: Body, context: Context) -> None:
    """Fold `phi_var = rhs; return phi_var;` into `return rhs;`."""

    def _walk(b: Body) -> None:
        for s in b.statements:
            if isinstance(s, IfElseStatement):
                _walk(s.if_body)
                if s.else_body is not None:
                    _walk(s.else_body)
            elif isinstance(s, (DoWhileLoop, SwitchStatement)):
                _walk(s.body)

        wr_idxs = [i for i, s in enumerate(b.statements) if s.should_write()]
        to_clear: Set[int] = set()
        for pos in range(len(wr_idxs) - 1):
            i0 = wr_idxs[pos]
            i1 = wr_idxs[pos + 1]
            s0 = b.statements[i0]
            s1 = b.statements[i1]
            if (
                not isinstance(s0, SimpleStatement)
                or s0.comments
                or s0.contents is None
                or not isinstance(s1, SimpleStatement)
                or s1.comments
                or not s1.is_jump
                or not isinstance(s1.contents, str)
            ):
                continue
            dest_name: Optional[str] = None
            rhs_expr: Optional[Expression] = None
            if isinstance(s0.contents, SetNaivePhiStmt):
                dest_name = s0.contents.phi.format(context.fmt)
                rhs_expr = s0.contents.expr
            elif isinstance(s0.contents, StoreStmt) and isinstance(
                s0.contents.dest, PlannedPhiExpr
            ):
                dest_name = s0.contents.dest.format(context.fmt)
                rhs_expr = s0.contents.source
            elif (
                isinstance(s0.contents, EvalOnceStmt)
                and not (
                    s0.contents.expr.emit_exactly_once and not s0.contents.expr.is_used
                )
                and s0.contents.expr.var.is_emitted
            ):
                dest_name = s0.contents.expr.var.format(context.fmt)
                rhs_expr = s0.contents.expr.wrapped_expr
            if dest_name is None or rhs_expr is None:
                continue
            if s1.contents == f"return {dest_name};":
                ret_s = format_expr(rhs_expr, context.fmt)
                s1.contents = f"return {ret_s};"
                to_clear.add(i0)
        for idx in to_clear:
            s_c = b.statements[idx]
            if isinstance(s_c, SimpleStatement):
                s_c.clear()

    _walk(body)


def _collapse_same_val_early_returns(body: Body, context: Context) -> None:
    """Fold `if (cond) { return X; } S; return X;` into `if (!cond) { S; } return X;`."""

    def _walk(b: Body) -> None:
        for s in b.statements:
            if isinstance(s, IfElseStatement):
                _walk(s.if_body)
                if s.else_body is not None:
                    _walk(s.else_body)
            elif isinstance(s, (DoWhileLoop, SwitchStatement)):
                _walk(s.body)

        changed = True
        while changed:
            changed = False
            wr_idxs = [i for i, s in enumerate(b.statements) if s.should_write()]
            if len(wr_idxs) < 3:
                break
            last_idx = wr_idxs[-1]
            last_st = b.statements[last_idx]
            if (
                not isinstance(last_st, SimpleStatement)
                or not last_st.is_jump
                or last_st.comments
                or not isinstance(last_st.contents, str)
                or not last_st.contents.startswith("return")
            ):
                break
            for pos in range(len(wr_idxs) - 2, -1, -1):
                cur_idx = wr_idxs[pos]
                st = b.statements[cur_idx]
                if isinstance(st, LabelStatement):
                    break
                if (
                    isinstance(st, IfElseStatement)
                    and st.else_body is None
                    and pos < len(wr_idxs) - 2
                    and not _contains_comma_cond(st.condition)
                    and not _has_live_label(st.if_body, context)
                ):
                    if_wr = [s for s in st.if_body.statements if s.should_write()]
                    if (
                        len(if_wr) == 1
                        and isinstance(if_wr[0], SimpleStatement)
                        and if_wr[0].is_jump
                        and not if_wr[0].comments
                        and if_wr[0].contents == last_st.contents
                    ):
                        mid_stmts = b.statements[cur_idx + 1 : last_idx]
                        mid_body = Body(st.if_body.print_node_comment, list(mid_stmts))
                        if not _has_live_label(mid_body, context):
                            b.statements = (
                                b.statements[:cur_idx]
                                + [
                                    IfElseStatement(
                                        st.condition.negated(), mid_body, None
                                    )
                                ]
                                + b.statements[last_idx:]
                            )
                            changed = True
                            break

    _walk(body)


def _collapse_assign_goto_returns(body: Body, context: Context) -> None:
    """Fold `phi_var = rhs; goto block_ret;` into `return rhs;` when block_ret only returns `phi_var`."""
    ret_var_by_label: Dict[str, Tuple[int, Optional[Cast]]] = {}
    for node in context.flow_graph.nodes:
        ret_node: Optional[ReturnNode] = None
        if isinstance(node, ReturnNode):
            ret_node = node
        elif (
            isinstance(node, BasicNode)
            and isinstance(node.successor, ReturnNode)
            and node.block.block_info is not None
            and not get_block_info(node).statements_to_write()
        ):
            ret_node = node.successor
        if ret_node is None or ret_node.block.is_safeguard:
            continue
        rinfo = ret_node.block.block_info
        if (
            not isinstance(rinfo, BlockInfo)
            or rinfo.statements_to_write()
            or rinfo.return_value is None
        ):
            continue
        rv = late_unwrap(rinfo.return_value)
        outer_cast: Optional[Cast] = None
        if isinstance(rv, Cast) and not isinstance(rv.expr, Cast):
            outer_cast = rv
            rv = late_unwrap(rv.expr)
        tid = _target_identity(rv)
        if tid is not None:
            ret_var_by_label[label_for_node(context, node)] = (tid, outer_cast)

    if not ret_var_by_label:
        return

    def _walk(b: Body) -> None:
        wr = b.statements
        out: List[Statement] = []
        i = 0
        while i < len(wr):
            s0 = wr[i]
            if isinstance(s0, IfElseStatement):
                _walk(s0.if_body)
                if s0.else_body is not None:
                    _walk(s0.else_body)
                out.append(s0)
                i += 1
                continue
            if isinstance(s0, (DoWhileLoop, SwitchStatement)):
                _walk(s0.body)
                out.append(s0)
                i += 1
                continue
            # Look ahead to next writable statement ignoring non-writable/Label-less placeholders
            nxt_i = i + 1
            while nxt_i < len(wr) and not wr[nxt_i].should_write():
                nxt_i += 1
            next_stmt = wr[nxt_i] if nxt_i < len(wr) else None
            if (
                next_stmt is not None
                and isinstance(s0, SimpleStatement)
                and isinstance(next_stmt, SimpleStatement)
                and next_stmt.is_jump
                and isinstance(next_stmt.contents, str)
                and next_stmt.contents.startswith("goto ")
                and next_stmt.contents.endswith(";")
                and nxt_i == i + 1
            ):
                lbl = next_stmt.contents[5:-1]
                if (
                    lbl in ret_var_by_label
                    and s0.contents is not None
                    and not s0.comments
                ):
                    tid_ret, outer_c = ret_var_by_label[lbl]
                    rhs_e: Optional[Expression] = None
                    tid_lhs: Optional[int] = None
                    if isinstance(s0.contents, SetNaivePhiStmt):
                        tid_lhs = _target_identity(s0.contents.phi)
                        rhs_e = s0.contents.expr
                    elif isinstance(s0.contents, StoreStmt) and isinstance(
                        s0.contents.dest, PlannedPhiExpr
                    ):
                        tid_lhs = _target_identity(s0.contents.dest)
                        rhs_e = s0.contents.source
                    if tid_lhs is not None and tid_lhs == tid_ret and rhs_e is not None:
                        ret_expr = (
                            Cast(
                                expr=rhs_e,
                                type=outer_c.type,
                                reinterpret=outer_c.reinterpret,
                                silent=outer_c.silent,
                            )
                            if outer_c is not None
                            else rhs_e
                        )
                        ret_s = format_expr(ret_expr, context.fmt)
                        out.append(SimpleStatement(f"return {ret_s};", is_jump=True))
                        context.is_void = False
                        i = nxt_i + 1
                        continue
            out.append(s0)
            i += 1
        b.statements = out

    _walk(body)
    _prune_unused_goto_nodes(body, context)


def build_body(context: Context, options: Options) -> Body:
    start_node: Node = context.flow_graph.entry_node()
    terminal_node: Node = context.flow_graph.terminal_node()
    is_reducible = context.flow_graph.is_reducible()

    body: Body
    if options.ifs and is_reducible:
        body = build_flowgraph_between(context, start_node, terminal_node)
        body.elide_empty_returns()
        if options.valid_syntax and options.target.compiler == Target.CompilerEnum.GCC:
            _collapse_gcc_ftu_utf_ifs(body, context)
            _collapse_assign_goto_returns(body, context)
            _collapse_stacked_label_or_ifs(body, context)
            _elide_fallthrough_gotos(body, context)
            _collapse_phi_return_pairs(body, context)
            _collapse_same_val_early_returns(body, context)
    else:
        body = Body(print_node_comment=context.options.debug)
        if options.ifs and not is_reducible:
            body.add_comment(
                "Flowgraph is not reducible, falling back to gotos-only mode."
            )
        body.extend(build_naive(context, context.flow_graph.nodes))

    # Check no nodes were skipped: build_flowgraph_between should hit every node in
    # well-formed (reducible) graphs; and build_naive explicitly emits every node
    for node in context.flow_graph.nodes:
        if node in context.emitted_nodes or isinstance(node, TerminalNode):
            continue
        if isinstance(node, ReturnNode) and not node.is_real():
            continue
        body.add_comment(
            f"bug: did not emit code for node #{node.name()}; contents below:"
        )
        emit_node(context, node, body)

    # Label switch nodes
    index = 0
    for node in context.flow_graph.nodes:
        if node in context.switch_nodes:
            context.switch_nodes[node] = index
            index += 1

    return body


def get_function_text(function_info: FunctionInfo, options: Options) -> str:
    fmt = options.formatter()
    context = Context(
        flow_graph=function_info.flow_graph,
        options=options,
        fmt=fmt,
        return_type=function_info.return_type,
    )
    body: Body = build_body(context, options)

    function_lines: List[str] = []

    if options.debug:
        function_lines.append("Here's the whole function!\n")

    for warning in function_info.stack_info.warnings:
        line = fmt.with_comments("", [f"Warning: {warning}"])
        if line:
            function_lines.append(line)

    if function_info.symbol.demangled_str is not None:
        line = fmt.with_comments("", [function_info.symbol.demangled_str])
        if line:
            function_lines.append(line)

    fn_name = function_info.symbol.c_symbol_name
    arg_strs = []
    for i, arg in enumerate(function_info.stack_info.arguments):
        if i == 0 and function_info.stack_info.replace_first_arg is not None:
            original_name, original_type = function_info.stack_info.replace_first_arg
            arg_strs.append(original_type.to_decl(original_name, fmt))
        else:
            arg_strs.append(arg.type.to_decl(arg.format(fmt), fmt))
    if function_info.stack_info.is_variadic:
        arg_strs.append("...")
    arg_str = ", ".join(arg_strs) or "void"

    fn_header = f"{fn_name}({arg_str})"

    if context.is_void:
        fn_header = f"void {fn_header}"
    else:
        fn_header = function_info.return_type.to_decl(fn_header, fmt)
    whitespace = "\n" if fmt.coding_style.newline_after_function else " "
    function_lines.append(f"{fn_header}{whitespace}{{")

    any_decl = False

    with fmt.indented():
        # Format the body first, because this can result in additional type inferencce
        formatted_body = body.format(fmt)

        if fmt.valid_syntax and fmt.used_bare_sp:
            sp_size = max(function_info.stack_info.allocated_stack_size, 0x10)
            function_lines.append(
                SimpleStatement(f"u8 sp[{fmt.format_int(sp_size)}];").format(fmt)
            )
            any_decl = True

        local_vars = function_info.stack_info.local_vars
        # GCC's stack is ordered low-to-high (e.g. `int sp10; int sp14;`)
        # IDO's and MWCC's stack is ordered high-to-low (e.g. `int sp14; int sp10;`)
        if options.target.compiler != Target.CompilerEnum.GCC:
            local_vars = local_vars[::-1]
        for local_var in local_vars:
            type_decl = local_var.toplevel_decl(fmt)
            if type_decl is not None:
                comments = []
                if local_var.value in function_info.stack_info.weak_stack_var_locations:
                    comments = ["compiler-managed"]
                function_lines.append(
                    SimpleStatement(f"{type_decl};", comments=comments).format(fmt)
                )
                any_decl = True

        temp_decls = []
        for var in function_info.stack_info.temp_vars:
            if var.is_emitted:
                type_decl = var.type.to_decl(var.format(fmt), fmt)
                temp_decls.append(f"{type_decl};")
                any_decl = True

        var_sort = (lambda d: d.split("_")[1]) if fmt.descending_regs else None

        for decl in sorted(temp_decls, key=var_sort, reverse=fmt.descending_regs):
            function_lines.append(SimpleStatement(decl).format(fmt))

        for phi_var in function_info.stack_info.naive_phi_vars:
            type_decl = phi_var.type.to_decl(phi_var.get_var_name(), fmt)
            function_lines.append(SimpleStatement(f"{type_decl};").format(fmt))
            any_decl = True

        # Create a variable to cast the original first argument to the assumed type
        if function_info.stack_info.replace_first_arg is not None:
            assert len(function_info.stack_info.arguments) >= 1
            replaced_arg = function_info.stack_info.arguments[0]
            original_name, original_type = function_info.stack_info.replace_first_arg

            lhs = replaced_arg.type.to_decl(replaced_arg.format(fmt), fmt)
            rhs = f"({replaced_arg.type.format(fmt)}) {original_name}"
            function_lines.append(SimpleStatement(f"{lhs} = {rhs};").format(fmt))

        if any_decl:
            function_lines.append("")

        function_lines.append(formatted_body)
        function_lines.append("}")
    full_function_text: str = "\n".join(function_lines)
    return full_function_text
