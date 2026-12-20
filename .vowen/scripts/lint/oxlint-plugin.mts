// Synced from vowen (.config/oxlint-plugin/vowen/no-dynamic-codegen/index.mts).
// Standalone zero-dependency Oxlint plugin providing vowen/no-dynamic-codegen.
// packages/ai/catalog/hooks/vowen/shared/suppression-rules.mts
const SUPPRESSION_RE = /(?:#|\/\*|\/\/)?\s*(?:eslint|oxlint)-disable(?:-line|-next-line)?\s+(?<rules>[^-\s][^\n]*?)(?:\s--\s|\s*\*\/|$)/m;
const MARKER_RULE_NAMES = Object.freeze({
	__proto__: null,
	"bag-param-optionality-naming": "vowen/bag-param-optionality-naming",
	"bare-semver": "vowen/prefer-lib-versions-over-semver",
	"bare-spawn-access": "vowen/no-bare-spawn-childproc-access",
	"boolean-trap": "vowen/no-boolean-trap-param",
	capture: "vowen/prefer-non-capturing-group",
	console: "vowen/no-console-prefer-logger",
	"cross-repo": "vowen/no-cross-repo-path",
	"deprecated-marker": "vowen/no-deprecation",
	"eslint-biome-ref": "vowen/no-eslint-biome-config-ref",
	"gitmodules-no-comment": "vowen/gitmodules-entry-has-comment",
	"global-fetch": "vowen/no-fetch-prefer-http-request",
	"inline-defer": "vowen/no-inline-defer-async",
	"literal-ellipsis": "vowen/prefer-ellipsis-char",
	logger: "vowen/no-console-prefer-logger",
	"logger-decoration": "vowen/no-logger-newline-literal",
	"long-comment-block": "vowen/max-comment-block-lines",
	"malformed-bypass-marker": "vowen/no-malformed-bypass-marker",
	"no-required-in-options-bag": "vowen/no-required-in-options-bag",
	npx: "vowen/no-npx-dlx",
	"object-property-order": "vowen/sort-object-literal-properties",
	"optional-positional-trap": "vowen/no-optional-positional-trap",
	"options-null-proto": "vowen/options-null-proto",
	"options-param-mutation": "vowen/no-options-param-mutation",
	"options-param-naming": "vowen/options-param-naming",
	"personal-path": "vowen/personal-path-placeholders",
	"pnpm-first": "vowen/docs-lead-with-pnpm",
	"pr-process-comment": "vowen/no-pr-process-comment",
	"private-path": "vowen/no-private-path-in-source",
	"process-stdio": "vowen/no-direct-stream-write",
	"raw-windows-test": "vowen/prefer-windows-test-helpers",
	"redundant-spread-fallback": "vowen/no-redundant-spread-fallback",
	"regex-alternation-order": "vowen/sort-regex-alternations",
	"schema-lib": "vowen/prefer-typebox-schema",
	"soak-exclude-no-date-annotation": "vowen/soak-exclude-has-date",
	"soak-window": "vowen/soak-window-is-honored",
	"vowen-api-key": "vowen/vowen-api-token-env",
	"source-method-order": "vowen/sort-source-methods",
	"spawn-stream-double-consume": "vowen/no-spawn-stream-double-consume",
	"spawnsync-code-field": "vowen/no-spawnsync-code-property",
	"stat-for-metadata": "vowen/prefer-exists-sync",
	"structured-clone": "vowen/no-structured-clone-prefer-json",
	"top-level-await": "vowen/no-top-level-await",
	"uncommented-regex": "vowen/require-regex-comment",
	"uses-no-stamp": "vowen/workflow-uses-has-stamp",
	"which-lookup": "vowen/no-which-for-local-bin"
});
const SCANNER_RULE_NAMES = Object.freeze([
	"vowen/docs-lead-with-pnpm",
	"vowen/gitmodules-entry-has-comment",
	"vowen/no-cross-repo-path",
	"vowen/no-direct-stream-write",
	"vowen/no-pr-process-comment",
	"vowen/soak-exclude-has-date",
	"vowen/soak-window-is-honored",
	"vowen/workflow-uses-has-stamp"
]);
function ruleNameForMarker(marker) {
	return Object.hasOwn(MARKER_RULE_NAMES, marker) ? MARKER_RULE_NAMES[marker] : void 0;
}
function suppressedRuleNames(line) {
	const list = SUPPRESSION_RE.exec(line)?.groups?.["rules"];
	if (!list) return [];
	return list.split(",").map((name) => name.trim()).filter(Boolean);
}
function suppressionWaives(line, rule) {
	if (typeof rule !== "string") return false;
	const canonical = ruleNameForMarker(rule) ?? rule;
	const bare = canonical.startsWith("vowen/") ? canonical.slice(6) : canonical;
	const names = suppressedRuleNames(line);
	for (let i = 0, { length } = names; i < length; i += 1) {
		const name = names[i];
		if (name === canonical || name === bare || name === `vowen/${bare}`) return true;
	}
	return false;
}

// .config/oxlint-plugin/lib/comment/markers.mts
const MAX_LEADING_COMMENT_LINES = 12;
const COMMENT_LINE_RE = /^\s*(?:\*|\/\*|\/\/)/;
function sourceTextOf(context) {
	const sourceCode = context.getSourceCode ? context.getSourceCode() : context.sourceCode;
	if (typeof sourceCode?.getText === "function") return sourceCode.getText();
	return sourceCode?.text ?? "";
}
function nodeStartLine(node, sourceText) {
	const locLine = node?.loc?.start?.line;
	if (typeof locLine === "number") return locLine;
	const start = node.range?.[0];
	if (typeof start !== "number") return -1;
	let line = 1;
	for (let i = 0; i < start && i < sourceText.length; i += 1) if (sourceText.charCodeAt(i) === 10) line += 1;
	return line;
}
function makeBypassChecker(context, rule) {
	return makeLineMatcher(context, { test: (line) => suppressionWaives(line, rule) });
}
function makeLineMatcher(context, bypassRe) {
	const sourceText = sourceTextOf(context);
	const sourceLines = sourceText.split(/\r?\n/);
	return function hasBypassComment(node) {
		const line = nodeStartLine(node, sourceText);
		if (line < 1) return false;
		const ownIdx = line - 1;
		if (ownIdx >= 0 && ownIdx < sourceLines.length && bypassRe.test(sourceLines[ownIdx])) return true;
		for (let idx = ownIdx - 1; idx >= 0 && idx >= ownIdx - 12; idx -= 1) {
			const text = sourceLines[idx] ?? "";
			if (bypassRe.test(text)) return true;
			if (text.trim() !== "" && !COMMENT_LINE_RE.test(text)) break;
		}
		return false;
	};
}

// .config/oxlint-plugin/vowen/no-dynamic-codegen/index.mts
const CALL_APPLY_BIND = /* @__PURE__ */ new Set([
	"apply",
	"bind",
	"call"
]);
const FUNCTION_CTORS = /* @__PURE__ */ new Set([
	"AsyncFunction",
	"AsyncGeneratorFunction",
	"Function",
	"GeneratorFunction"
]);
const GLOBAL_RECEIVERS = /* @__PURE__ */ new Set([
	"global",
	"globalThis",
	"self",
	"window"
]);
const REALM_SET = /* @__PURE__ */ new Set(["ShadowRealm"]);
const REFLECT_SET = /* @__PURE__ */ new Set(["Reflect"]);
const TRANSPARENT_WRAPPERS = /* @__PURE__ */ new Set([
	"ChainExpression",
	"ParenthesizedExpression",
	"TSAsExpression",
	"TSNonNullExpression",
	"TSSatisfiesExpression",
	"TSTypeAssertion"
]);
const VM_DIRECT_METHODS = /* @__PURE__ */ new Set([
	"compileFunction",
	"runInContext",
	"runInNewContext",
	"runInThisContext"
]);
const VM_MODULE_CTORS = /* @__PURE__ */ new Set(["SourceTextModule", "SyntheticModule"]);
const VM_SPECIFIERS = /* @__PURE__ */ new Set(["node:vm", "vm"]);
function identifierName(node) {
	return node?.type === "Identifier" ? node.name : void 0;
}
function staticStringValue(node) {
	if (node?.type === "Literal" && typeof node.value === "string") return node.value;
	if (node?.type === "TemplateLiteral" && node.expressions.length === 0) return node.quasis[0].value.cooked;
}
function memberPropName(node) {
	const prop = node.property;
	return node.computed ? staticStringValue(prop) : identifierName(prop);
}
function propertyKeyName(prop) {
	const key = prop.key;
	return prop.computed ? staticStringValue(key) : identifierName(key) ?? staticStringValue(key);
}
function bindingIdentifierName(node) {
	return identifierName(node.type === "AssignmentPattern" ? node.left : node);
}
function unwrapExpr(node) {
	let cur = node;
	for (;;) if (cur.type === "SequenceExpression") {
		const exprs = cur.expressions;
		cur = exprs[exprs.length - 1];
	} else if (TRANSPARENT_WRAPPERS.has(cur.type)) cur = cur.expression;
	else return cur;
}
function isGlobalIdentifier(node, sourceCode) {
	for (let scope = sourceCode.getScope(node); scope; scope = scope.upper) {
		const variable = scope.set.get(node.name);
		if (variable) return variable.defs.length === 0;
	}
	return true;
}
function isGlobalReceiver(node, sourceCode) {
	const cur = unwrapExpr(node);
	const id = identifierName(cur);
	if (id) return GLOBAL_RECEIVERS.has(id) && isGlobalIdentifier(cur, sourceCode);
	if (cur.type === "MemberExpression") {
		const prop = memberPropName(cur);
		return prop !== void 0 && GLOBAL_RECEIVERS.has(prop) && isGlobalReceiver(cur.object, sourceCode);
	}
	return false;
}
function globalTargetName(node, targets, sourceCode, requireUnshadowed) {
	const id = identifierName(node);
	if (id) return targets.has(id) && (!requireUnshadowed || isGlobalIdentifier(node, sourceCode)) ? id : void 0;
	if (node.type === "MemberExpression") {
		const prop = memberPropName(node);
		return prop && targets.has(prop) && isGlobalReceiver(node.object, sourceCode) ? prop : void 0;
	}
}
function unscopedName(node) {
	const id = identifierName(node);
	if (id) return id;
	return node.type === "MemberExpression" ? memberPropName(node) : void 0;
}
function isVmReceiver(node, vmNamespaces, sourceCode) {
	const cur = unwrapExpr(node);
	const id = identifierName(cur);
	if (!id) return false;
	return vmNamespaces.has(id) || id === "vm" && isGlobalIdentifier(cur, sourceCode);
}
function vmTargetName(node, targets, vmNamespaces, sourceCode) {
	const id = identifierName(node);
	if (id) return targets.has(id) ? id : void 0;
	if (node.type === "MemberExpression") {
		const prop = memberPropName(node);
		return prop && targets.has(prop) && isVmReceiver(node.object, vmNamespaces, sourceCode) ? prop : void 0;
	}
}
function isVmScriptCallee(callee, vmNamespaces, vmScriptNames, sourceCode) {
	const id = identifierName(callee);
	if (id) return vmScriptNames.has(id);
	return callee.type === "MemberExpression" && memberPropName(callee) === "Script" && isVmReceiver(callee.object, vmNamespaces, sourceCode);
}
function firstStringArg(node) {
	return staticStringValue(node.arguments[0]);
}
function isVmLoaderExpr(node) {
	const inner = node.type === "AwaitExpression" ? unwrapExpr(node.argument) : node;
	if (inner.type === "ImportExpression") {
		const source = staticStringValue(inner.source);
		return source !== void 0 && VM_SPECIFIERS.has(source);
	}
	if (inner.type === "CallExpression") {
		const name = unscopedName(unwrapExpr(inner.callee));
		if (name === "require" || name === "getBuiltinModule") {
			const spec = firstStringArg(inner);
			return spec !== void 0 && VM_SPECIFIERS.has(spec);
		}
	}
	return false;
}
function recordVmPattern(id, vmNamespaces, vmScriptNames) {
	const name = identifierName(id);
	if (name) {
		vmNamespaces.add(name);
		return;
	}
	if (id.type === "ObjectPattern") {
		const props = id.properties;
		for (let i = 0, { length } = props; i < length; i += 1) {
			const prop = props[i];
			if (prop.type === "Property" && propertyKeyName(prop) === "Script") {
				const local = bindingIdentifierName(prop.value);
				if (local) vmScriptNames.add(local);
			}
		}
	}
}
function isTypeQueryIdentifier(node) {
	let cur = node.parent;
	while (cur.type === "TSQualifiedName") cur = cur.parent;
	return cur.type === "TSTypeQuery";
}
const rule = {
	meta: {
		type: "problem",
		docs: {
			description: "Disallow dynamic code generation, realm creation, and node:vm module synthesis (`new Function`, `eval`, `ShadowRealm`, `node:vm`, `_compile`).",
			category: "Security",
			recommended: true
		},
		messages: {
			bannedEval: "Dynamic `eval()` is forbidden \u2014 it breaks AOT compilation and strict CSP.",
			bannedFunction: "Dynamic `{{name}}` constructor is forbidden \u2014 it breaks AOT compilation and strict CSP.",
			bannedModuleCompile: "Dynamic `Module.prototype._compile()` is forbidden \u2014 use static imports instead.",
			bannedRealm: "`ShadowRealm` is forbidden \u2014 dynamic realm creation breaks AOT compilation.",
			bannedVm: "`{{name}}` (`node:vm` / dynamic module or context execution) is forbidden \u2014 it breaks AOT compilation."
		},
		schema: []
	},
	create(context) {
		const { sourceCode } = context;
		const hasBypassComment = makeBypassChecker(context, "vowen/no-dynamic-codegen");
		const vmNamespaces = /* @__PURE__ */ new Set();
		const vmScriptNames = /* @__PURE__ */ new Set();
		function reportIfAllowed(node, messageId, data) {
			if (hasBypassComment(node)) return;
			context.report(data ? {
				node,
				messageId,
				data
			} : {
				node,
				messageId
			});
		}
		function checkGlobalEvalDestructure(node, target) {
			if (target.type !== "ObjectPattern") return;
			const props = target.properties;
			for (let i = 0, { length } = props; i < length; i += 1) {
				const prop = props[i];
				if (prop.type === "Property" && propertyKeyName(prop) === "eval") {
					reportIfAllowed(node, "bannedEval");
					return;
				}
			}
		}
		function trackBinding(node, target, value) {
			if (isGlobalReceiver(value, sourceCode)) {
				checkGlobalEvalDestructure(node, target);
				return;
			}
			if (isVmLoaderExpr(value) || isVmReceiver(value, vmNamespaces, sourceCode)) {
				recordVmPattern(target, vmNamespaces, vmScriptNames);
				return;
			}
			if (isVmScriptCallee(value, vmNamespaces, vmScriptNames, sourceCode)) {
				const local = identifierName(target);
				if (local) vmScriptNames.add(local);
			}
		}
		function checkConstructorTarget(node, target, prefix) {
			const fnName = globalTargetName(target, FUNCTION_CTORS, sourceCode);
			if (fnName) {
				reportIfAllowed(node, "bannedFunction", { name: `${prefix}${fnName}` });
				return true;
			}
			if (globalTargetName(target, REALM_SET, sourceCode)) {
				reportIfAllowed(node, "bannedRealm");
				return true;
			}
			if (isVmScriptCallee(target, vmNamespaces, vmScriptNames, sourceCode)) {
				reportIfAllowed(node, "bannedVm", { name: "new Script" });
				return true;
			}
			const vmModule = vmTargetName(target, VM_MODULE_CTORS, vmNamespaces, sourceCode);
			if (vmModule) {
				reportIfAllowed(node, "bannedVm", { name: `new ${vmModule}` });
				return true;
			}
			return false;
		}
		function checkCallApplyBind(node, callee) {
			if (callee.type !== "MemberExpression") return false;
			const prop = memberPropName(callee);
			if (!prop || !CALL_APPLY_BIND.has(prop)) return false;
			const fnName = globalTargetName(unwrapExpr(callee.object), FUNCTION_CTORS, sourceCode);
			if (fnName) {
				reportIfAllowed(node, "bannedFunction", { name: fnName });
				return true;
			}
			return false;
		}
		function checkReflectCall(node, callee) {
			if (callee.type !== "MemberExpression") return false;
			const method = memberPropName(callee);
			if (method !== "apply" && method !== "construct") return false;
			if (!globalTargetName(unwrapExpr(callee.object), REFLECT_SET, sourceCode, true)) return false;
			const args = node.arguments;
			if (args.length === 0) return false;
			const target = unwrapExpr(args[0]);
			if (method === "construct") return checkConstructorTarget(node, target, "");
			const fnName = globalTargetName(target, FUNCTION_CTORS, sourceCode);
			if (fnName) {
				reportIfAllowed(node, "bannedFunction", { name: fnName });
				return true;
			}
			return false;
		}
		function checkGlobalCall(node, callee) {
			const fnName = globalTargetName(callee, FUNCTION_CTORS, sourceCode);
			if (fnName) {
				reportIfAllowed(node, "bannedFunction", { name: fnName });
				return true;
			}
			if (globalTargetName(callee, REALM_SET, sourceCode)) {
				reportIfAllowed(node, "bannedRealm");
				return true;
			}
			return false;
		}
		return {
			"Program:exit"(node) {
				const globalScope = sourceCode.getScope(node);
				const evalVar = globalScope.set.get("eval");
				const refs = evalVar ? evalVar.references : globalScope.through;
				for (let i = 0, { length } = refs; i < length; i += 1) {
					const id = refs[i].identifier;
					if (id.name === "eval" && !isTypeQueryIdentifier(id)) reportIfAllowed(id, "bannedEval");
				}
			},
			AssignmentExpression(node) {
				trackBinding(node, node.left, unwrapExpr(node.right));
			},
			ImportDeclaration(node) {
				const source = node.source.value;
				if (!VM_SPECIFIERS.has(source)) return;
				if (node.importKind === "type") return;
				const specifiers = node.specifiers;
				let hasValueSpecifier = specifiers.length === 0;
				for (let i = 0, { length } = specifiers; i < length; i += 1) {
					const spec = specifiers[i];
					if (spec.importKind === "type") continue;
					hasValueSpecifier = true;
					const local = spec.local.name;
					if (spec.type === "ImportSpecifier") {
						if ((identifierName(spec.imported) ?? staticStringValue(spec.imported)) === "Script") vmScriptNames.add(local);
					} else vmNamespaces.add(local);
				}
				if (hasValueSpecifier) reportIfAllowed(node, "bannedVm", { name: source });
			},
			ImportExpression(node) {
				const source = staticStringValue(node.source);
				if (source !== void 0 && VM_SPECIFIERS.has(source)) reportIfAllowed(node, "bannedVm", { name: source });
			},
			MemberExpression(node) {
				if (memberPropName(node) === "eval" && isGlobalReceiver(node.object, sourceCode)) reportIfAllowed(node, "bannedEval");
			},
			VariableDeclarator(node) {
				if (!node.init) return;
				trackBinding(node, node.id, unwrapExpr(node.init));
			},
			CallExpression(node) {
				const callee = unwrapExpr(node.callee);
				if (checkCallApplyBind(node, callee) || checkReflectCall(node, callee) || checkGlobalCall(node, callee)) return;
				const vmModule = vmTargetName(callee, VM_MODULE_CTORS, vmNamespaces, sourceCode);
				if (vmModule) {
					reportIfAllowed(node, "bannedVm", { name: vmModule });
					return;
				}
				const name = unscopedName(callee);
				if (!name) return;
				if (name === "_compile") {
					reportIfAllowed(node, "bannedModuleCompile");
					return;
				}
				if (VM_DIRECT_METHODS.has(name)) {
					reportIfAllowed(node, "bannedVm", { name });
					return;
				}
				if (name === "require" || name === "getBuiltinModule") {
					const spec = firstStringArg(node);
					if (spec && VM_SPECIFIERS.has(spec)) reportIfAllowed(node, "bannedVm", { name: spec });
				}
			},
			NewExpression(node) {
				checkConstructorTarget(node, unwrapExpr(node.callee), "new ");
			}
		};
	}
};

// entry.mts
var entry_default = {
	meta: {
		name: "vowen",
		version: "0.5.0"
	},
	rules: { "no-dynamic-codegen": rule }
};

export { entry_default as default };
