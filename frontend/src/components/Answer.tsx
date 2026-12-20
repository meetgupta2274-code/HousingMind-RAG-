import { useMemo } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'

import { citationRef, linkCitations } from '../lib/citations'

interface Props {
  text: string
  refs: ReadonlySet<number>
  onCite: (ref: number) => void
}

/**
 * Renders the model's Markdown. react-markdown never renders raw HTML, so model output
 * cannot inject markup or scripts. Citations [n] become buttons that jump to listing n.
 */
export function Answer({ text, refs, onCite }: Props) {
  const markdown = useMemo(() => linkCitations(text, refs), [text, refs])
  const components = useMemo<Components>(
    () => ({
      a({ href, children }) {
        const ref = citationRef(href)
        if (ref !== null) {
          return (
            <button
              type="button"
              className="citation"
              onClick={() => onCite(ref)}
              aria-label={`Show listing ${ref}`}
            >
              {ref}
            </button>
          )
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer nofollow">
            {children}
          </a>
        )
      },
      // the answer sits inside a chat bubble: keep headings small and semantic
      h1: ({ children }) => <h4>{children}</h4>,
      h2: ({ children }) => <h4>{children}</h4>,
      h3: ({ children }) => <h4>{children}</h4>,
      img: () => null,
    }),
    [onCite],
  )
  return (
    <div className="answer">
      <ReactMarkdown components={components}>{markdown}</ReactMarkdown>
    </div>
  )
}
