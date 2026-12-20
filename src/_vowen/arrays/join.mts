/**
 * @file Vowen copypasta: Oxford-comma disjunction list formatter.
 */

let disjunctionFormatter: Intl.ListFormat | undefined

export function joinOr(values: readonly string[]): string {
  if (values.length === 0) {
    return ''
  }
  disjunctionFormatter ??= new Intl.ListFormat('en', {
    style: 'long',
    type: 'disjunction',
  })
  return disjunctionFormatter.format(values)
}
