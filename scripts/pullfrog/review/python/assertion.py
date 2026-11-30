"""Independently replay one narrowly defined Python pytest equality assertion."""
import ast
import json
import math
import os
import re
import sys


PRIMITIVES = (type(None), bool, int, float, str)


def primitive(value):
    if type(value) not in PRIMITIVES:
        raise ValueError("only primitive values are supported")
    if type(value) is int and abs(value) > 2**53 - 1:
        raise ValueError("integer cannot round-trip through JSON in JavaScript")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("non-finite floats are unsupported")
    # JSON consumers cannot distinguish an integral Python float from an int.
    # Abstain rather than allowing that type loss to create a false finding.
    if type(value) is float and value.is_integer():
        raise ValueError("integral floats cannot round-trip through JSON types")
    return value


def literal(node):
    if isinstance(node, ast.Constant):
        return primitive(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
        value = primitive(node.operand.value)
        if type(value) not in (int, float):
            raise ValueError("signed literal must be numeric")
        return -value if isinstance(node.op, ast.USub) else value
    raise ValueError("only literal primitive bindings are supported")


def module_path(path):
    if not isinstance(path, str) or not path.endswith(".py") or "/" in path or "\\" in path:
        raise ValueError("invalid Python path")
    normalized = os.path.normpath(path)
    if normalized != path or normalized in ("__init__.py", "conftest.py") or normalized.startswith("_"):
        raise ValueError("path must identify a unique root module")
    return os.path.dirname(path), os.path.basename(path)[:-3]


def is_math_import(node):
    return (isinstance(node, ast.Import) and len(node.names) == 1
            and node.names[0].name == 'math' and node.names[0].asname is None)


def validate_return(node, bindings, has_math):
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in ('abs', 'round') and fn.id not in bindings:
            arity = 1
        elif (has_math and 'math' not in bindings and isinstance(fn, ast.Attribute)
              and isinstance(fn.value, ast.Name) and fn.value.id == 'math'):
            arity = {'floor': 1, 'copysign': 2}.get(fn.attr)
        else:
            arity = None
        if arity is None or len(node.args) != arity or node.keywords:
            raise ValueError('unsupported numeric call')
        for arg in node.args:
            validate_return(arg, bindings, has_math)
        return
    allowed = (ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp,
               ast.UAdd, ast.USub, ast.Add, ast.Sub, ast.Compare,
               ast.Eq, ast.NotEq, ast.Gt, ast.GtE, ast.Lt, ast.LtE)
    if not isinstance(node, allowed) or isinstance(node, ast.Name) and node.id not in bindings:
        raise ValueError('unsupported return expression')
    if isinstance(node, ast.Constant):
        primitive(node.value)
    for item in ast.iter_child_nodes(node):
        validate_return(item, bindings, has_math)


def replay(data):
    source_dir, module = module_path(data["path"])
    test_dir, test_module = module_path(data["testPath"])
    if (source_dir != test_dir or module == test_module or module in sys.stdlib_module_names
            or not (test_module.startswith("test_") or test_module.endswith("_test"))):
        raise ValueError("source and test must be sibling root modules")

    if any(re.search(r"coding[:=]", line) for key in ("source", "test")
           for line in data[key].splitlines()[:2]):
        raise ValueError("custom Python source encodings are unsupported")
    source = ast.parse(data["source"])
    test = ast.parse(data["test"])
    has_math = len(source.body) == 2 and is_math_import(source.body[0])
    body = source.body[1:] if has_math else source.body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise ValueError("source must contain one function")
    function = body[0]
    if function.name in ('math', 'abs', 'round'):
        raise ValueError('function shadows a replay builtin')
    if function.name.startswith("_") or any(arg.arg.startswith("_") for arg in function.args.args):
        raise ValueError("private names are unsupported")
    if getattr(function, "type_params", ()) or function.decorator_list or function.returns or function.type_comment or function.args.vararg or function.args.kwarg or function.args.kwonlyargs or function.args.defaults or function.args.kw_defaults or any(arg.annotation for arg in function.args.args + function.args.posonlyargs):
        raise ValueError("function signature is unsupported")
    if not function.args.args or function.args.posonlyargs or len({arg.arg for arg in function.args.args}) != len(function.args.args):
        raise ValueError("function must accept named positional arguments")
    if len(function.body) != 1 or not isinstance(function.body[0], ast.Return) or function.body[0].value is None:
        raise ValueError("function must have one direct return")
    returned = function.body[0].value

    bindings = {}
    imported = None
    test_functions = []
    for item in test.body:
        if isinstance(item, ast.ImportFrom):
            if item.level or item.module != module or len(item.names) != 1 or item.names[0].name != function.name or item.names[0].asname:
                raise ValueError("test must import the exact function from its sibling module")
            if imported is not None:
                raise ValueError("ambiguous imports")
            imported = function.name
        elif isinstance(item, ast.Assign) and not item.type_comment and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
            name = item.targets[0].id
            if name in bindings or name == imported or name.startswith(("_", "pytest")) or name in {arg.arg for arg in function.args.args}:
                raise ValueError("binding redefinition")
            bindings[name] = literal(item.value)
        elif isinstance(item, ast.FunctionDef) and item.name.startswith("test_"):
            test_functions.append(item)
        else:
            raise ValueError("unsupported test module statement")
    if imported is None or len(test_functions) != 1 or len(test.body) < 2 or function.name in bindings:
        raise ValueError("test must have one import, bindings, and one test")
    test_fn = test_functions[0]
    if test_fn.name == imported or test_fn.name in bindings:
        raise ValueError("test function was rebound")
    if getattr(test_fn, "type_params", ()) or test_fn.decorator_list or test_fn.returns or test_fn.args.args or test_fn.args.posonlyargs or test_fn.args.kwonlyargs or test_fn.args.vararg or test_fn.args.kwarg or test_fn.args.defaults or test_fn.args.kw_defaults:
        raise ValueError("test fixtures and decorators are unsupported")
    if len(test_fn.body) != 1 or not isinstance(test_fn.body[0], ast.Assert):
        raise ValueError("test must contain one active assertion")
    assertion = test_fn.body[0]
    if assertion.msg is not None or not isinstance(assertion.test, ast.Compare) or len(assertion.test.ops) != 1 or not isinstance(assertion.test.ops[0], ast.Eq):
        raise ValueError("test must contain one equality assertion")
    left, expected_node = assertion.test.left, assertion.test.comparators[0]
    if not (isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == imported and not left.keywords and len(left.args) == len(function.args.args)):
        raise ValueError("assertion must call the imported function directly")
    input_value = {}
    for parameter, argument in zip(function.args.args, left.args):
        if isinstance(argument, ast.Name) and argument.id in bindings:
            input_value[parameter.arg] = bindings[argument.id]
        else:
            input_value[parameter.arg] = literal(argument)
    expected = bindings[expected_node.id] if isinstance(expected_node, ast.Name) and expected_node.id in bindings else literal(expected_node)

    # The shared expression verifier handles evaluation. Only primitive scalar
    # operations have the equality semantics the finding reporter models.
    validate_return(returned, input_value, has_math)
    return {"name": function.name, "input": input_value, "expected": expected,
            "expression": ast.unparse(returned), "line": assertion.lineno}


def main():
    data = json.load(sys.stdin, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("invalid JSON number")))
    result = replay(data)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (SyntaxError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        sys.exit(1)
