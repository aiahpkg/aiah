import type { ReviewUnit } from '../review.mts'

export const MAX_SHADOW_EXCERPTS = 24
const MAX_EXCERPTS_PER_HUNK = 8
const EXCERPT_BYTES = 1600
const boundary =
  /^\s*(?:(?:export|default|pub(?:\([^)]*\))?|async|unsafe|static)\s+)*(?:(?:function\*?|def|fn|class|func)\s+\w|\w+\s*:\s*(?:async\s+)?\([^)]*\)\s*=>)/

interface Line {
  text: string
  oldLine: number
  newLine: number
}

export function sectionPriority(section: readonly Line[]): number {
  const additions = section.filter(line => line.text.startsWith('+'))
  if (
    additions.some(line => {
      const text = line.text.slice(1).trimStart()
      return (
        !/^(?:import\b|\/\/)/.test(text) &&
        /\b(?:return|yield|throw|await)\b/.test(text)
      )
    })
  ) {
    return 2
  }
  return Number(additions.length > 0)
}

export function changedSections(patch: string): Line[][] {
  const [header, ...lines] = patch.split('\n')
  const match = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(header ?? '')
  if (!match) {
    return []
  }
  let oldLine = Number(match[1])
  let newLine = Number(match[2])
  const sections: Line[][] = []
  let current: Line[] = []
  let bytes = 0
  for (const text of lines) {
    if (!/^[ +-]/.test(text)) {
      continue
    }
    const line = { text, oldLine, newLine }
    oldLine += Number(!text.startsWith('+'))
    newLine += Number(!text.startsWith('-'))
    const size = Buffer.byteLength(text) + 1
    if (
      current.length &&
      (boundary.test(text.slice(1)) || bytes + size > EXCERPT_BYTES)
    ) {
      sections.push(current)
      current = []
      bytes = 0
    }
    if (size <= EXCERPT_BYTES) {
      current.push(line)
      bytes += size
    }
  }
  if (current.length) {
    sections.push(current)
  }
  return sections.filter(section =>
    section.some(line => /^[+-]/.test(line.text)),
  )
}

export function splitModelHunk(unit: ReviewUnit): ReviewUnit[] {
  const sections = changedSections(unit.patch)
  return sections
    .map((section, index) => ({ index, section }))
    .toSorted((a, b) => sectionPriority(b.section) - sectionPriority(a.section))
    .slice(0, MAX_EXCERPTS_PER_HUNK)
    .map(({ section, index }) => {
      const first =
        section.find(line => line.text.startsWith('+')) ??
        section.find(line => line.text.startsWith('-'))!
      const side = first.text.startsWith('+') ? 'head' : 'base'
      return {
        path: unit.path,
        side,
        line: side === 'head' ? first.newLine : first.oldLine,
        patch:
          `Excerpt ${index + 1} of ${sections.length} from the hunk at ${unit.side} line ${unit.line}.\n` +
          section.map(line => line.text).join('\n'),
        excerpt: { index: index + 1, line: unit.line, side: unit.side },
      }
    })
}
