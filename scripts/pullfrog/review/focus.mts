export type ReviewFocus = 'boundary' | 'argument-shape' | 'side-effect'

export function selectReviewFocus(
  patch: string,
  contract: string,
): ReviewFocus | undefined {
  const changed = patch
    .split('\n')
    .filter(line => /^[+-](?![+-])/.test(line))
    .join('\n')
  if (/\b(?:isArray|typeof|instanceof)\b/.test(changed)) {
    return 'argument-shape'
  }
  const guardChanged = /\b(?:if|return|throw)\b/.test(changed)
  if (!guardChanged) {
    return undefined
  }
  if (/\b(?:call\w*|invok\w*|mutat\w*|throw\w*)\b/i.test(contract)) {
    return 'side-effect'
  }
  if (
    /\b(?:empty|zero|min(?:imum)?|max(?:imum)?|limit|boundary)\b/i.test(
      contract,
    )
  ) {
    return 'boundary'
  }
  return undefined
}
