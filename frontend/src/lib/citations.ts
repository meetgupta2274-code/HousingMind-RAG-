// The answer cites listings as [1], [2]. Turn them into in-page links "#src-1" that the
// Markdown renderer shows as small buttons. Real Markdown links like [text](url) are untouched.

const CITATION = /\[(\d{1,2})\](?!\()/g

export const CITATION_PREFIX = '#src-'

export function linkCitations(markdown: string, validRefs: ReadonlySet<number>): string {
  return markdown.replace(CITATION, (match, ref: string) =>
    validRefs.has(Number(ref)) ? `[${ref}](${CITATION_PREFIX}${ref})` : match,
  )
}

export function citationRef(href: string | undefined): number | null {
  if (!href?.startsWith(CITATION_PREFIX)) return null
  const ref = Number(href.slice(CITATION_PREFIX.length))
  return Number.isInteger(ref) ? ref : null
}

/** DOM id of listing card `ref` inside one answer. */
export const sourceElementId = (messageId: string, ref: number) => `${messageId}-src-${ref}`
