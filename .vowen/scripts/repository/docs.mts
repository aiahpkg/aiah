import { existsSync, readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'

type CheckTimelessDocsFn = (
  file: string,
  content: string,
) => Array<{ line: number; message: string }>

let checkTimelessDocsText: CheckTimelessDocsFn = () => []
try {
  const timelessMod =
    (await import('../code-is-law/check-timeless-docs.mts')) as {
      checkTimelessDocsText?: CheckTimelessDocsFn
    }
  if (typeof timelessMod.checkTimelessDocsText === 'function') {
    checkTimelessDocsText = timelessMod.checkTimelessDocsText
  }
} catch {
  // Optional when check/code-is-law is not installed in the consumer repo.
}

export type DocIssueKind = 'placement' | 'link' | 'readability' | 'style'

export interface DocIssue {
  kind: DocIssueKind
  file: string
  line?: number
  message: string
}

export interface DocStyleOptions {
  maxGradeLevel?: number
  maxSentenceWords?: number
  includeArchives?: boolean
}

export interface DocStyleReport {
  filesChecked: number
  proseFilesChecked: number
  errors: DocIssue[]
  warnings: DocIssue[]
}

const STANDARD_DOC_BASENAMES = new Set([
  'AGENTS.md',
  'ATTRIBUTION.md',
  'CHANGELOG.md',
  'CLAUDE.md',
  'CODE_OF_CONDUCT.md',
  'CONTRIBUTING.md',
  'LICENSE.md',
  'README.md',
  'SECURITY.md',
])

const SKIP_DIRS = new Set([
  '.cache',
  '.git',
  '.github',
  '.repo-map',
  'build',
  'dist',
  'node_modules',
  'target',
  'test262',
  'third_party',
  'upstream',
])

const VOWEN_SENTINEL_FILES = new Set([
  '.vowen/scripts/setup/disabled-ca-dir/README.md',
])

const STYLE_RULES: ReadonlyArray<{
  pattern: RegExp
  message: string
}> = [
  {
    pattern:
      /\b(simply|easily|obviously|trivially|effortlessly|straightforward)\b/i,
    message:
      'Avoid minimizing or hype words (Google developer style); remove "$0"',
  },
  {
    pattern:
      /\bjust\s+(?:run|call|use|add|pass|set|import|install|open|click|copy|type|put|create)\b/i,
    message:
      'Avoid minimizing "just <verb>" in instructions (Google developer style); use direct imperative instead of "$0"',
  },
  {
    pattern: /\b(e\.g\.|i\.e\.|etc\.|et\s+al\.)/i,
    message:
      'Avoid Latin abbreviation "$0" (Google developer style); write plain English ("for example", "that is", "and more")',
  },
  {
    pattern: /\blet['’]s\b/i,
    message:
      'Avoid "let\'s" (Google developer style); address the reader directly with "you" or imperative verbs',
  },
  {
    pattern:
      /\bwill\s+(?:return|output|throw|fail|parse|emit|create|produce|run|print|exit|reject|accept)\b/i,
    message:
      'Use present tense instead of future tense "$0" (Google developer style)',
  },
]

const BARE_LINK_TEXT_RE = /\[(?:click\s+here|here)\]\(/i
const DEFAULT_MAX_GRADE = 6.9
const DEFAULT_MAX_SENTENCE_WORDS = 28
const MIN_PROSE_WORDS_FOR_FK = 40

function normalizeRel(root: string, file: string): string {
  return path.relative(root, file).replaceAll(path.sep, '/')
}

function listAllMarkdownFiles(root: string, dir = root): string[] {
  const results: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) {
        continue
      }
      results.push(...listAllMarkdownFiles(root, full))
    } else if (entry.isFile() && entry.name.endsWith('.md')) {
      results.push(normalizeRel(root, full))
    }
  }
  return results.toSorted()
}

function readVowenManagedFiles(root: string): Set<string> {
  const lockPath = path.join(root, '.vowen/snippets.lock.json')
  if (!existsSync(lockPath)) {
    return new Set()
  }
  const parsed = JSON.parse(readFileSync(lockPath, 'utf8')) as {
    files?: Record<string, unknown>
  }
  return new Set(Object.keys(parsed.files ?? {}))
}

function isTemplateSourceFile(rel: string): boolean {
  return (
    rel.startsWith('packages/ai/catalog/') ||
    rel.startsWith('template/') ||
    rel.startsWith('npm/glnz/npm/')
  )
}

function isActiveGuideFile(rel: string): boolean {
  if (
    rel.includes('/archive/') ||
    rel.includes('/experiments/') ||
    rel.startsWith('docs/audit/') ||
    rel.startsWith('docs/perf/') ||
    rel.startsWith('lang/rs/docs/performance/') ||
    rel.startsWith('conformance/') ||
    rel.startsWith('.config/') ||
    rel === 'AGENTS.md'
  ) {
    return false
  }
  return (
    rel === 'README.md' ||
    rel.startsWith('docs/') ||
    /^lang\/[^/]+\/README\.md$/u.test(rel)
  )
}

export function countSyllables(rawWord: string): number {
  const word = rawWord.toLowerCase().replace(/[^a-z]/g, '')
  if (word.length === 0) {
    return 0
  }
  if (word.length <= 3) {
    return 1
  }
  const stripped = word
    .replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/u, '')
    .replace(/^y/u, '')
  const groups = stripped.match(/[aeiouy]{1,2}/gu)
  return Math.max(1, groups ? groups.length : 1)
}

function stripNonProseLines(markdown: string): string[] {
  const lines = markdown.split('\n')
  const proseLines: string[] = []
  let inFence = false

  for (const raw of lines) {
    const trimmed = raw.trim()
    if (/^(?:```|~~~)/u.test(trimmed)) {
      inFence = !inFence
      continue
    }
    if (inFence) {
      continue
    }
    if (
      !trimmed ||
      trimmed.startsWith('#') ||
      trimmed.startsWith('|') ||
      trimmed.startsWith('<!--') ||
      trimmed.startsWith('<details') ||
      trimmed.startsWith('</details') ||
      trimmed.startsWith('<summary') ||
      trimmed.startsWith('</summary') ||
      /^[-*_]{3,}$/u.test(trimmed)
    ) {
      continue
    }
    proseLines.push(raw)
  }
  return proseLines
}

function cleanProseLine(line: string): string {
  return line
    .replace(/^\s*(?:[-*+]|\d+\.)\s+/u, '')
    .replace(/^\s*>\s*/u, '')
    .replace(/`[^`]*`/gu, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/gu, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/gu, '$1')
    .replace(/https?:\/\/\S+/gu, ' ')
    .replace(/<[^>]+>/gu, ' ')
    .replace(/[*_~]/gu, '')
    .trim()
}

export interface ReadabilityMetrics {
  words: number
  sentences: number
  syllables: number
  gradeLevel: number
  longestSentenceWords: number
}

export function measureReadability(markdown: string): ReadabilityMetrics {
  const cleanedLines = stripNonProseLines(markdown)
    .map(cleanProseLine)
    .filter(Boolean)
  const sentences: string[] = []

  for (const line of cleanedLines) {
    const parts = line
      .split(/(?<=[.!?])\s+/u)
      .map(part => part.trim())
      .filter(Boolean)
    for (const part of parts) {
      const wordsInPart = part.match(/[A-Za-z]+(?:'[A-Za-z]+)?/gu)
      if (wordsInPart && wordsInPart.length >= 3) {
        sentences.push(part)
      }
    }
  }

  let totalWords = 0
  let totalSyllables = 0
  let longestSentenceWords = 0

  for (const sentence of sentences) {
    const words = sentence.match(/[A-Za-z]+(?:'[A-Za-z]+)?/gu) ?? []
    totalWords += words.length
    if (words.length > longestSentenceWords) {
      longestSentenceWords = words.length
    }
    for (const word of words) {
      totalSyllables += countSyllables(word)
    }
  }

  if (totalWords === 0 || sentences.length === 0) {
    return {
      words: 0,
      sentences: 0,
      syllables: 0,
      gradeLevel: 0,
      longestSentenceWords: 0,
    }
  }

  const gradeLevel =
    0.39 * (totalWords / sentences.length) +
    11.8 * (totalSyllables / totalWords) -
    15.59

  return {
    words: totalWords,
    sentences: sentences.length,
    syllables: totalSyllables,
    gradeLevel: Number(gradeLevel.toFixed(2)),
    longestSentenceWords,
  }
}

function checkPlacement(
  file: string,
  vowenManaged: Set<string>,
  errors: DocIssue[],
): void {
  if (file.startsWith('.vowen/')) {
    if (VOWEN_SENTINEL_FILES.has(file)) {
      return
    }
    errors.push({
      kind: 'placement',
      file,
      message:
        'Markdown files are disallowed inside .vowen/; move narrative docs under docs/',
    })
    return
  }
  if (vowenManaged.has(file)) {
    return
  }
  if (
    /(?:^|\/)(?:docs|agents|agents\.md|\.agents|skills)\//u.test(file) ||
    /(?:^|\/)data\/[^/]+\.generated\.md$/u.test(file)
  ) {
    return
  }
  if (!STANDARD_DOC_BASENAMES.has(path.basename(file))) {
    errors.push({
      kind: 'placement',
      file,
      message:
        'Free-floating markdown file; place under docs/, agents/, agents.md/, skills/, or use a standard root doc filename',
    })
  }
}

const AGENTS_DOC_LINK_RE =
  /\[[^\]]*\]\((?:\.\/)?agents\/[^)]+\.md(?:#[^)]*)?\)/u

function checkAgentsIndex(
  file: string,
  content: string,
  errors: DocIssue[],
): void {
  if (path.basename(file) !== 'AGENTS.md') {
    return
  }
  const lines = content.split('\n')
  let inFence = false
  let hasAgentsDocLink = false

  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    if (/^\s*(?:```|~~~)/u.test(line)) {
      inFence = !inFence
      continue
    }
    if (inFence) {
      continue
    }
    if (AGENTS_DOC_LINK_RE.test(line)) {
      hasAgentsDocLink = true
      continue
    }
    if (/^\s*[-*+]\s+/u.test(line)) {
      errors.push({
        kind: 'placement',
        file,
        line: i + 1,
        message:
          'Move inline rule from AGENTS.md into a topic doc under agents.md/*.md and link to it',
      })
    }
  }

  if (!hasAgentsDocLink) {
    errors.push({
      kind: 'placement',
      file,
      message:
        'AGENTS.md must point to topic docs under agents.md/*.md instead of holding inline rules',
    })
  }
}

function checkLinks(
  root: string,
  file: string,
  content: string,
  errors: DocIssue[],
): void {
  const dir = path.dirname(path.join(root, file))
  const lines = content.split('\n')
  let inFence = false

  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    if (/^\s*(?:```|~~~)/u.test(line)) {
      inFence = !inFence
      continue
    }
    if (inFence) {
      continue
    }
    const noInlineCode = line.replace(/`[^`]*`/gu, '')
    for (const match of noInlineCode.matchAll(/\[[^\]]*\]\(([^)]+)\)/gu)) {
      const target = match[1]?.trim().split(/\s+/u)[0] ?? ''
      if (!target || /^(?:https?:|mailto:|#|<)/iu.test(target)) {
        continue
      }
      const filePart = target.split('#')[0] ?? ''
      if (!filePart) {
        continue
      }
      const resolved = path.resolve(dir, filePart)
      if (!existsSync(resolved)) {
        errors.push({
          kind: 'link',
          file,
          line: i + 1,
          message: `Broken relative link "${target}"`,
        })
      }
    }
  }
}

function checkStyleAndReadability(
  file: string,
  content: string,
  options: Required<DocStyleOptions>,
  target: DocIssue[],
): void {
  const lines = content.split('\n')
  let inFence = false

  for (let i = 0, { length } = lines; i < length; i += 1) {
    const line = lines[i]!
    const trimmed = line.trim()
    if (/^(?:```|~~~)/u.test(trimmed)) {
      inFence = !inFence
      continue
    }
    if (inFence || trimmed.startsWith('|') || trimmed.startsWith('#')) {
      continue
    }
    const noCode = line.replace(/`[^`]*`/gu, ' ')
    if (BARE_LINK_TEXT_RE.test(noCode)) {
      target.push({
        kind: 'style',
        file,
        line: i + 1,
        message:
          'Avoid "click here" or bare "here" link text (Google developer style); use descriptive link text',
      })
    }
    const plain = noCode
      .replace(/\[([^\]]+)\]\([^)]*\)/gu, '$1')
      .replace(/https?:\/\/\S+/gu, ' ')
    for (const rule of STYLE_RULES) {
      const match = rule.pattern.exec(plain)
      if (match) {
        target.push({
          kind: 'style',
          file,
          line: i + 1,
          message: rule.message.replace('$0', match[0]),
        })
      }
    }
  }

  for (const violation of checkTimelessDocsText(file, content)) {
    target.push({
      kind: 'style',
      file,
      line: violation.line,
      message: violation.message,
    })
  }

  const metrics = measureReadability(content)
  if (
    metrics.words >= MIN_PROSE_WORDS_FOR_FK &&
    metrics.gradeLevel > options.maxGradeLevel
  ) {
    target.push({
      kind: 'readability',
      file,
      message: `Flesch-Kincaid grade level is ${metrics.gradeLevel} (target <= ${options.maxGradeLevel}, 3rd-6th grade reading level; ${metrics.words} prose words across ${metrics.sentences} sentences)`,
    })
  }
  if (
    metrics.words >= MIN_PROSE_WORDS_FOR_FK &&
    metrics.longestSentenceWords > options.maxSentenceWords
  ) {
    target.push({
      kind: 'readability',
      file,
      message: `Longest prose sentence has ${metrics.longestSentenceWords} words (target <= ${options.maxSentenceWords} words; split long sentences)`,
    })
  }
}

export function validateDocs(
  root: string,
  options: DocStyleOptions = {},
): DocStyleReport {
  const resolved: Required<DocStyleOptions> = {
    maxGradeLevel: options.maxGradeLevel ?? DEFAULT_MAX_GRADE,
    maxSentenceWords: options.maxSentenceWords ?? DEFAULT_MAX_SENTENCE_WORDS,
    includeArchives: options.includeArchives ?? false,
  }
  const files = listAllMarkdownFiles(root).filter(
    file => !isTemplateSourceFile(file),
  )
  const vowenManaged = readVowenManagedFiles(root)
  const errors: DocIssue[] = []
  const warnings: DocIssue[] = []
  let proseFilesChecked = 0

  for (const file of files) {
    checkPlacement(file, vowenManaged, errors)
    const content = readFileSync(path.join(root, file), 'utf8')
    checkLinks(root, file, content, errors)
    checkAgentsIndex(file, content, errors)

    if (isActiveGuideFile(file)) {
      proseFilesChecked += 1
      checkStyleAndReadability(file, content, resolved, errors)
    } else if (resolved.includeArchives) {
      checkStyleAndReadability(file, content, resolved, warnings)
    }
  }

  return {
    filesChecked: files.length,
    proseFilesChecked,
    errors,
    warnings,
  }
}

export function runDocsCheck(
  root: string,
  options: DocStyleOptions = {},
): number {
  const report = validateDocs(root, options)
  for (const warning of report.warnings) {
    const loc = warning.line ? `:${warning.line}` : ''
    console.warn(
      `[warn:${warning.kind}] ${warning.file}${loc}: ${warning.message}`,
    )
  }
  for (const error of report.errors) {
    const loc = error.line ? `:${error.line}` : ''
    console.error(`[${error.kind}] ${error.file}${loc}: ${error.message}`)
  }
  if (report.errors.length > 0) {
    return 1
  }
  console.log(
    `docs check passed: ${report.filesChecked} markdown files checked (${report.proseFilesChecked} guides verified for 3rd-6th grade reading level and Google developer style).`,
  )
  return 0
}
