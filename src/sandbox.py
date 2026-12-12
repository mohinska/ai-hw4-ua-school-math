"""Runs one model-written Python program in its own process (stdlib only; script: code on stdin, prints `answer`).
Numbers are exact: a decimal literal is a Fraction and "/" divides exactly, so 207 / 10 is 207/10 and 0.1 * 3 is 3/10.
Allowed: arithmetic, loops, comprehensions, sum / len / range ..., gcd, lcm, isqrt, school round(x, n), Fraction,
`import math` / `import fractions`. No other imports, no files. ponytail: this limits our own models' output
(isolated process, memory limit, timeout in prompts.run_program), it is not a sandbox against hostile code."""
import ast
import builtins
import math
import sys
from fractions import Fraction

MAX_DIGITS = 30                  # larger results count as a failed program
MEMORY_LIMIT = 2 << 30           # bytes
SAFE_BUILTINS = "abs min max sum len range int list set tuple sorted enumerate zip all any map filter bool str print"
SAFE_IMPORTS = {"math", "fractions"}


def round_half_up(x, n=0):
    """School rounding to n decimal places (n < 0: tens, hundreds, ...); halves go up, unlike Python's round."""
    step = Fraction(10) ** -int(n)
    sign = -1 if x < 0 else 1
    return sign * math.floor(abs(Fraction(x)) / step + Fraction(1, 2)) * step


def integer_args(func):
    """Wrap an integer-only function (gcd, lcm, isqrt) so it takes Fractions that are whole numbers."""
    def wrapped(*args):
        if any(Fraction(a).denominator != 1 for a in args):
            raise ValueError("integer arguments expected")
        return func(*(int(a) for a in args))
    return wrapped


def exact_div(a, b):
    return Fraction(a) / Fraction(b)


def safe_import(name, *args, **kwargs):
    if name not in SAFE_IMPORTS:
        raise ImportError(f"import of {name} is not allowed")
    return __import__(name, *args, **kwargs)


class Exact(ast.NodeTransformer):
    """Decimal literals -> Fraction("2.07"), a / b -> exact_div(a, b)."""
    def visit_Constant(self, node):
        if isinstance(node.value, float):
            return ast.copy_location(ast.Call(ast.Name("Fraction", ast.Load()), [ast.Constant(repr(node.value))], []), node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Div):
            return ast.copy_location(ast.Call(ast.Name("exact_div", ast.Load()), [node.left, node.right], []), node)
        return node


def main():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    except (ImportError, ValueError, OSError):
        pass   # not available on every platform
    tree = ast.fix_missing_locations(Exact().visit(ast.parse(sys.stdin.read())))
    scope = {"__builtins__": {**{name: getattr(builtins, name) for name in SAFE_BUILTINS.split()}, "__import__": safe_import},
             "Fraction": Fraction, "exact_div": exact_div, "round": round_half_up,
             "gcd": integer_args(math.gcd), "lcm": integer_args(math.lcm), "isqrt": integer_args(math.isqrt)}
    exec(compile(tree, "<program>", "exec"), scope)
    value = scope["answer"]
    if isinstance(value, float):   # math.sqrt, 2 ** 0.5, ...: the value to 9 places
        value = Fraction(repr(round(value, 9)))
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise TypeError("answer must be a number")
    if len(str(abs(Fraction(value).numerator))) > MAX_DIGITS:
        raise ValueError("answer too large")
    print(Fraction(value))


if __name__ == "__main__":
    main()
