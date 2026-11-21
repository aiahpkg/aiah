"""Replay pure expression nodes against JSON bindings without compiling PR source."""
import ast
import json
import operator
import sys


def evaluate(node, bindings):
    def value(child):
        return evaluate(child, bindings)

    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (type(None), bool, int, float, str):
        return node.value
    if isinstance(node, ast.List):
        return [value(item) for item in node.elts]
    if isinstance(node, ast.IfExp):
        return value(node.body if value(node.test) else node.orelse)
    if isinstance(node, ast.Subscript):
        return value(node.value)[value(node.slice)]
    if isinstance(node, ast.Slice):
        return slice(*(value(part) if part is not None else None
                       for part in (node.lower, node.upper, node.step)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -value(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = value(node.left), value(node.right)
        if type(left) in (int, float) and type(right) in (int, float):
            return left + right if isinstance(node.op, ast.Add) else left - right
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = value(node.left), value(node.comparators[0])
        operations = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                      ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
                      ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
        return operations[type(node.ops[0])](left, right)
    if isinstance(node, ast.Call) and not node.keywords:
        args = [value(arg) for arg in node.args]
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id not in bindings:
            functions = {'list': list, 'len': len, 'bool': bool, 'max': max, 'min': min}
            return functions[fn.id](*args)
        if isinstance(fn, ast.Attribute):
            if isinstance(fn.value, ast.Name) and fn.value.id == 'dict' and 'dict' not in bindings and fn.attr == 'fromkeys' and len(args) == 1:
                return dict.fromkeys(*args)
            receiver = value(fn.value)
            methods = {(str, 'removeprefix'): str.removeprefix, (str, 'lstrip'): str.lstrip,
                       (dict, 'keys'): dict.keys, (dict, 'values'): dict.values}
            return methods[type(receiver), fn.attr](receiver, *args)
    raise ValueError('unsupported expression')


def safe_json_integer(token):
    number = int(token)
    if abs(number) > 2**53 - 1:
        raise ValueError('integer exceeds the exact JSON consumer range')
    return number


def replay():
    data = json.load(sys.stdin, parse_int=safe_json_integer)
    results = [evaluate(ast.parse(source, mode='eval').body, data['bindings'])
               for source in data['sources']]
    # JSON would silently stringify non-string dictionary keys.
    for result in results:
        serialized = json.dumps(result, allow_nan=False)
        if json.loads(serialized, parse_int=safe_json_integer) != result:
            raise ValueError('result cannot round-trip through JSON')
    print(json.dumps(dict(zip(('before', 'after'), results)), allow_nan=False))


if __name__ == '__main__':
    try:
        replay()
    except (SyntaxError, ValueError, OverflowError, KeyError, TypeError, IndexError, RecursionError):
        sys.exit(1)
