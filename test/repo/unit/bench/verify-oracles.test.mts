import { describe, expect, it } from 'vitest'

import {
  callsSymbol,
  hasInterpolatedTemplateLiteral,
  hasLooseEquality,
  hasStrictEquality,
  importsSymbol,
  isEquivalentConcatTemplate,
  isEquivalentTemplateRewrite,
  isKnownStringValue,
  isKnownStringIdentifier,
  isEarlierDirectConstInBlock,
  findVariableDeclarations,
  hasEquivalentConcatOperands,
  isStandaloneTemplateLiteralPatch,
  isStringLiteral,
  isObject,
  isTemplateLiteralPatch,
  isValidJavaScript,
  nearestBlock,
  parseOracleNodes,
  equivalentAst,
  equivalentPlainValue,
  comparableKeys,
  repairResolvesLintErrors,
  repairPreservesBehavior,
} from '../../../../src/bench/verify-oracles.mts'
import type { OracleNode } from '../../../../src/bench/verify-oracles.mts'
import {
  CODE_PATCH_INPUT,
  CODE_REPAIR_INPUT,
  CODE_REPAIR_LINT_ERRORS,
} from '../../../../src/bench/fixtures.mts'

describe('JavaScript verification oracles', () => {
  it('uses JavaScript grammar instead of counting braces in strings and comments', () => {
    expect(isValidJavaScript("const text = '}'; // {\n")).toBe(true)
    expect(isValidJavaScript('const text = ;')).toBe(false)
    expect(isValidJavaScript('function incomplete() {')).toBe(false)
  })

  it('only recognizes equality operators in expressions', () => {
    expect(hasLooseEquality("const note = 'a == b'; // x != y\n")).toBe(false)
    expect(hasLooseEquality('const same = left == right')).toBe(true)
    expect(hasLooseEquality('const different = left != right')).toBe(true)
    expect(hasLooseEquality('const same = left === right')).toBe(false)
    expect(hasStrictEquality('const note = "==="')).toBe(false)
    expect(hasStrictEquality('const same = left === right')).toBe(true)
  })

  it('recognizes local import bindings across aliases and multiline declarations', () => {
    expect(
      importsSymbol("import {\n readFile as read\n} from 'node:fs'", 'read'),
    ).toBe(true)
    expect(
      importsSymbol("import { readFile as read } from 'node:fs'", 'readFile'),
    ).toBe(false)
    expect(importsSymbol("import read from 'reader'", 'read')).toBe(true)
    expect(importsSymbol("import * as read from 'reader'", 'read')).toBe(true)
    expect(
      importsSymbol(
        "// import { read } from 'reader'\nconst note = 'import read'",
        'read',
      ),
    ).toBe(false)
  })

  it('recognizes real calls and interpolations while ignoring examples inside strings', () => {
    expect(callsSymbol("const note = 'join(a, b)'", 'join')).toBe(false)
    expect(callsSymbol('join(a, b)', 'join')).toBe(true)
    expect(callsSymbol('object.join(a, b)', 'join')).toBe(false)
    expect(
      hasInterpolatedTemplateLiteral('const text = "`Hello ${name}`"'),
    ).toBe(false)
    expect(hasInterpolatedTemplateLiteral('const text = `Hello`')).toBe(false)
    expect(hasInterpolatedTemplateLiteral('const text = `Hello ${name}`')).toBe(
      true,
    )
  })

  it('checks all supplied lint failures against parsed code', () => {
    const lint = "'unused' is declared but its value is never used"
    expect(
      repairResolvesLintErrors(
        { fixed: "// import unused\nconst text = '} =='" },
        lint,
      ),
    ).toBe(true)
    expect(
      repairResolvesLintErrors(
        { fixed: "import {\n unused\n} from 'module'" },
        lint,
      ),
    ).toBe(false)
    expect(repairResolvesLintErrors({ fixed: 'const same = a == b' }, '')).toBe(
      false,
    )
    expect(repairResolvesLintErrors({ fixed: 'const same = ;' }, '')).toBe(
      false,
    )
  })

  it('accepts only the requested lint edits while allowing formatting changes', () => {
    const fixed = `import { join } from "node:path";

export function resolveConfigPath(root, name) {
  if (name === "") {
    return join(root, "default.json");
  }
  return join(root, name);
}`
    expect(
      repairPreservesBehavior(
        fixed,
        CODE_REPAIR_INPUT,
        CODE_REPAIR_LINT_ERRORS,
      ),
    ).toBe(true)
  })

  it('rejects a syntactically valid repair that changes the returned behavior', () => {
    const fixed = `import { join } from 'node:path'
export function resolveConfigPath(root, name) {
  if (name === '') return join(root, 'wrong.json')
  return join(root, name)
}`
    expect(
      repairPreservesBehavior(
        fixed,
        CODE_REPAIR_INPUT,
        CODE_REPAIR_LINT_ERRORS,
      ),
    ).toBe(false)
  })

  it('rejects a repair that deletes the function and its side effects', () => {
    expect(
      repairPreservesBehavior(
        'export function resolveConfigPath() { return true }',
        CODE_REPAIR_INPUT,
        CODE_REPAIR_LINT_ERRORS,
      ),
    ).toBe(false)
  })

  it('rejects a repair that adds an unrelated side-effect import', () => {
    const original = "import { deepEqual } from 'node:assert'\nconst result = 1"
    const fixed = "import 'unrelated'\nconst result = 1"
    expect(
      repairPreservesBehavior(fixed, original, CODE_REPAIR_LINT_ERRORS),
    ).toBe(false)
  })

  it('rejects malformed repair JavaScript without attempting execution', () => {
    expect(
      repairPreservesBehavior(
        'export function resolveConfigPath() { return ;',
        CODE_REPAIR_INPUT,
        CODE_REPAIR_LINT_ERRORS,
      ),
    ).toBe(false)
  })

  it('rejects lint metadata that does not match an import in the source', () => {
    expect(
      repairPreservesBehavior(
        'const ready = true',
        'const ready = true',
        "'missing' is imported but never used",
      ),
    ).toBe(false)
  })
})

describe('template rewrite proof helpers', () => {
  const converted =
    'function greet(name) {\n  const safeName = `${name}`\n  console.log(`Hello ${safeName}`)\n}'

  it('proves a same-block const string binding and matching template operands', () => {
    const originalNodes = parseOracleNodes(CODE_PATCH_INPUT)!
    const original = originalNodes[0]!
    const after = parseOracleNodes(converted)!
    const concat = originalNodes.find(
      node => node.type === 'BinaryExpression' && node['operator'] === '+',
    )!
    const template = after.find(
      node =>
        node.type === 'TemplateLiteral' &&
        Array.isArray(node['expressions']) &&
        node['expressions'].some(
          expression =>
            typeof expression === 'object' &&
            expression !== null &&
            'name' in expression &&
            expression.name === 'safeName',
        ),
    )!
    const right = concat['right']
    const originalBlock = nearestBlock(original, concat)
    const declaration = originalNodes.find(
      node => node.type === 'VariableDeclarator' && node['id'] !== undefined,
    )!
    const declarationRecord = findVariableDeclarations(original, 'safeName')[0]!
    expect(isKnownStringValue(right, original, concat)).toBe(true)
    expect(isKnownStringIdentifier(right as OracleNode, original, concat)).toBe(
      true,
    )
    expect(findVariableDeclarations(original, 'safeName')).toHaveLength(1)
    expect(findVariableDeclarations(original, 'absent')).toHaveLength(0)
    expect(isStringLiteral(concat['left'])).toBe(true)
    expect(isStringLiteral({ type: 'Literal', value: 1 })).toBe(false)
    expect(
      isEarlierDirectConstInBlock(
        declarationRecord.declaration,
        declarationRecord.parent,
        right as OracleNode,
        original,
        concat,
      ),
    ).toBe(true)
    expect(nearestBlock(original, declaration)).toBe(originalBlock)
    expect(hasEquivalentConcatOperands(concat, template, original)).toBe(true)
    expect(isEquivalentConcatTemplate(concat, template, original)).toBe(true)
    expect(isEquivalentTemplateRewrite(CODE_PATCH_INPUT, converted)).toBe(true)
  })

  it('rejects loop-initializer bindings in the direct string proof', () => {
    const source =
      'function greet(name) {\n  for (const label = `${name}`; false; ) {}\n  return "Hello " + label\n}'
    const nodes = parseOracleNodes(source)!
    const root = nodes[0]!
    const concat = nodes.find(
      node => node.type === 'BinaryExpression' && node['operator'] === '+',
    )!
    expect(isKnownStringValue(concat['right'], root, concat)).toBe(false)
  })

  it('rejects non-node, non-string, non-identifier, and already-seen values', () => {
    const source = 'function f() { const text = text; return "hi" + text }'
    const nodes = parseOracleNodes(source)!
    const root = nodes[0]!
    const use = nodes.find(
      node => node.type === 'BinaryExpression' && node['operator'] === '+',
    )!
    const literalRoot = parseOracleNodes('const n = 1')!
    const number = literalRoot.find(node => node.type === 'Literal')!
    const callRoot = parseOracleNodes('const value = getValue()')!
    const call = callRoot.find(node => node.type === 'CallExpression')!
    expect(isKnownStringValue(null, root, use)).toBe(false)
    expect(isKnownStringValue(number, literalRoot[0]!, use)).toBe(false)
    expect(isKnownStringValue(call, callRoot[0]!, call)).toBe(false)
    expect(isKnownStringValue(use['right'], root, use, new Set(['text']))).toBe(
      false,
    )
  })

  it('compares AST and plain values while ignoring only source-form metadata', () => {
    expect(
      equivalentAst(
        parseOracleNodes("const x = 'hello'")![0],
        parseOracleNodes('const x = "hello"')![0],
      ),
    ).toBe(true)
    expect(
      equivalentPlainValue(
        { raw: '"hello"', cooked: 'hello' },
        { raw: "'hello'", cooked: 'hello' },
      ),
    ).toBe(true)
    expect(
      comparableKeys({
        type: 'Identifier',
        name: 'x',
        start: 1,
        end: 2,
        raw: 'x',
      }),
    ).toEqual(['type', 'name'])
    expect(isObject({ cooked: 'x' })).toBe(true)
    expect(isObject(null)).toBe(false)
    expect(equivalentPlainValue([], {})).toBe(false)
    expect(equivalentPlainValue(['x'], ['x'])).toBe(true)
    expect(equivalentPlainValue({ cooked: 'x' }, null)).toBe(false)
  })
})

describe('template-literal patch verification', () => {
  it('does not count an existing untouched template as a new template conversion', () => {
    const original = 'const text = `Hello ${name}`\nconst count = 1\n'
    const patch =
      '--- a/greet.js\n+++ b/greet.js\n@@ -2 +2 @@\n-const count = 1\n+const count = 2\n'
    expect(isTemplateLiteralPatch({ patch }, original)).toBe(false)
  })

  const original = `function greet(name) {
  const safeName = \`\${name}\`
  console.log("Hello " + safeName)
}`

  it('applies a partial hunk and compares the complete before and after ASTs', () => {
    const prefix =
      '--- a/greet.js\n+++ b/greet.js\n@@ -3 +3 @@\n-  console.log("Hello " + safeName)\n+'
    expect(
      isTemplateLiteralPatch(
        { patch: `${prefix}  console.log(\`Hello \${safeName}\`)\n` },
        original,
      ),
    ).toBe(true)
    expect(
      isTemplateLiteralPatch(
        { patch: `${prefix}  alert(\`Hello \${safeName}\`)\n` },
        original,
      ),
    ).toBe(false)
  })

  it('accepts one proven conversion without an original by reconstructing both sides', () => {
    const patch =
      '--- a/greet.js\n+++ b/greet.js\n@@ -1,4 +1,4 @@\n function greet(name) {\n   const safeName = `${name}`\n-  console.log("Hello " + safeName)\n+  console.log(`Hello ${safeName}`)\n }\n'
    expect(isTemplateLiteralPatch({ patch })).toBe(true)
  })

  it('rejects unproven operands and behavior changes in greeting or interpolation', () => {
    const unproven =
      '--- a/greet.js\n+++ b/greet.js\n@@ -1 +1 @@\n-const text = "Hello " + name\n+const text = `Hello ${name}`\n'
    expect(isTemplateLiteralPatch({ patch: unproven })).toBe(false)

    const header =
      '--- a/greet.js\n+++ b/greet.js\n@@ -3 +3 @@\n-  console.log("Hello " + safeName)\n+'
    expect(
      isTemplateLiteralPatch(
        { patch: `${header}  console.log(\`Hi \${safeName}\`)\n` },
        original,
      ),
    ).toBe(false)
    expect(
      isTemplateLiteralPatch(
        { patch: `${header}  console.log(\`Hello \${name}\`)\n` },
        original,
      ),
    ).toBe(false)
  })

  it('does not prove a same-named outer const for a shadowing function parameter', () => {
    const shadowed =
      'const safeName = `outer`\nfunction greet(safeName) {\n  return "Hello " + safeName\n}'
    const patch =
      '--- a/greet.js\n+++ b/greet.js\n@@ -3 +3 @@\n-  return "Hello " + safeName\n+  return `Hello ${safeName}`\n'
    expect(isTemplateLiteralPatch({ patch }, shadowed)).toBe(false)
  })

  it('abstains when the same name is declared in a sibling lexical block', () => {
    const siblings =
      'function greet(flag, name) {\n  if (flag) {\n    const label = `left`\n    return "Hello " + label\n  }\n  {\n    const label = `${name}`\n    return "Hello " + label\n  }\n}'
    const patch =
      '--- a/greet.js\n+++ b/greet.js\n@@ -8 +8 @@\n-    return "Hello " + label\n+    return `Hello ${label}`\n'
    expect(isTemplateLiteralPatch({ patch }, siblings)).toBe(false)
  })

  it('does not treat a for-loop initializer binding as visible after the loop', () => {
    const loopScoped =
      'function greet(name) {\n  for (const label = `${name}`; false; ) {\n    break\n  }\n  return "Hello " + label\n}'
    const patch =
      '--- a/greet.js\n+++ b/greet.js\n@@ -5 +5 @@\n-  return "Hello " + label\n+  return `Hello ${label}`\n'
    expect(isTemplateLiteralPatch({ patch }, loopScoped)).toBe(false)
  })

  it('rejects extra edits and malformed replacement syntax', () => {
    const header =
      '--- a/greet.js\n+++ b/greet.js\n@@ -3 +3 @@\n-  console.log("Hello " + safeName)\n+'
    expect(
      isTemplateLiteralPatch(
        {
          patch: `${header}  console.log(\`Hello \${safeName}\`); console.log('extra')\n`,
        },
        original,
      ),
    ).toBe(false)
    expect(
      isTemplateLiteralPatch({
        patch:
          '--- a/greet.js\n+++ b/greet.js\n@@ -1 +1 @@\n-const text = "Hello " + name\n+const text = ;\n',
      }),
    ).toBe(false)
  })

  it('reconstructs no-newline hunks and rejects malformed headers or multiple edits', () => {
    const noNewline =
      '--- a/value.js\n+++ b/value.js\n@@ -1 +1 @@\n-const text = "Hello " + "world"\n+const text = `Hello ${"world"}`\n\\ No newline at end of file\n'
    expect(isTemplateLiteralPatch({ patch: noNewline })).toBe(true)
    expect(isStandaloneTemplateLiteralPatch(noNewline)).toBe(true)
    expect(isTemplateLiteralPatch({ patch: 'not-a-diff' })).toBe(false)

    const multipleHunks =
      '--- a/value.js\n+++ b/value.js\n@@ -1 +1 @@\n-const text = "Hello " + "world"\n+const text = `Hello ${"world"}`\n@@ -3 +3 @@\n-const count = 1\n+const count = 2\n'
    expect(isTemplateLiteralPatch({ patch: multipleHunks })).toBe(false)
  })
})
