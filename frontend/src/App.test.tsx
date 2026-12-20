import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import App from './App'
import { happyStream, jsonResponse, meta, streamResponse } from './test/fixtures'

function mockServer(streamBody = happyStream) {
  const fetchMock = vi.fn((url: string) =>
    Promise.resolve(url.endsWith('/meta') ? jsonResponse(meta) : streamResponse(streamBody)),
  )
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('App', () => {
  it('shows what the data covers and example questions', async () => {
    mockServer()
    render(<App />)
    expect(await screen.findByText('28,159 listings')).toBeInTheDocument()
    expect(screen.getByRole('list', { name: 'What the data covers' })).toHaveTextContent(
      /Chennai 4,195/,
    )
    expect(screen.getByRole('status', { name: '' })).toHaveTextContent('Online')
    expect(
      screen.getByRole('button', { name: /median price of a 2 BHK in Chennai/ }),
    ).toBeEnabled()
  })

  it('asks a question and renders filters, stats, answer and cited sources', async () => {
    const user = userEvent.setup()
    mockServer()
    render(<App />)
    await screen.findByText('28,159 listings')

    await user.type(screen.getByLabelText('Ask a question'), '3 bhk in Powai{Enter}')

    const answer = await screen.findByRole('article', { name: 'Answer' })
    await within(answer).findByText(/Answered in 1.5 s/)

    // what the system understood, including the relaxed amenity warning
    expect(within(answer).getByText('Powai, Mumbai')).toBeInTheDocument()
    expect(within(answer).getByText('3 BHK')).toBeInTheDocument()
    expect(within(answer).getByText(/Can't filter by swimming pool/)).toBeInTheDocument()

    // exact statistics
    expect(within(answer).getByText('₹1.74 crore')).toBeInTheDocument()

    // streamed markdown with a working citation
    expect(within(answer).getByText('34', { selector: 'strong' })).toBeInTheDocument()
    const cite = within(answer).getByRole('button', { name: 'Show listing 1' })
    await user.click(cite)
    await waitFor(() =>
      expect(within(answer).getByText('3 BHK · Powai, Mumbai').closest('li')).toHaveClass('highlight'),
    )

    // the question bubble is there and the box is cleared
    expect(screen.getByRole('article', { name: 'Your question' })).toHaveTextContent('3 bhk in Powai')
    expect(screen.getByLabelText('Ask a question')).toHaveValue('')
  })

  it('shows a retry button when the server is busy', async () => {
    const user = userEvent.setup()
    const fetchMock = vi.fn((url: string) =>
      Promise.resolve(
        url.endsWith('/meta')
          ? jsonResponse(meta)
          : jsonResponse({ error: { code: 'llm_rate_limited', message: 'x', request_id: 'abc123' } }, 429),
      ),
    )
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await screen.findByText('28,159 listings')
    await user.type(screen.getByLabelText('Ask a question'), 'flats in Mumbai{Enter}')

    expect(await screen.findByRole('alert')).toHaveTextContent(/busy/)
    fetchMock.mockImplementation((url: string) =>
      Promise.resolve(url.endsWith('/meta') ? jsonResponse(meta) : streamResponse(happyStream)),
    )
    await user.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText(/Answered in/)).toBeInTheDocument()
  })

  it('never renders HTML from the model', async () => {
    const user = userEvent.setup()
    const evil = happyStream.replace(
      'There are **34** homes.',
      'There are <img src=x onerror=alert(1)> <script>alert(2)</script> homes.',
    )
    mockServer(evil)
    const { container } = render(<App />)
    await screen.findByText('28,159 listings')
    await user.type(screen.getByLabelText('Ask a question'), 'test question{Enter}')
    await screen.findByText(/Answered in/)
    expect(container.querySelector('script')).toBeNull()
    expect(container.querySelector('img')).toBeNull()
  })

  it('disables asking while the server is offline', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    render(<App />)
    expect(screen.getByLabelText('Ask a question')).toBeDisabled()
  })
})
