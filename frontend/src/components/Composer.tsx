import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'

import { MAX_QUESTION_LENGTH } from '../api/client'

interface Props {
  busy: boolean
  disabled: boolean
  placeholder: string
  onSend: (question: string) => void
  onStop: () => void
}

export function Composer({ busy, disabled, placeholder, onSend, onStop }: Props) {
  const [value, setValue] = useState('')
  const input = useRef<HTMLTextAreaElement>(null)
  const trimmed = value.trim()
  const tooLong = value.length > MAX_QUESTION_LENGTH
  const canSend = !busy && !disabled && trimmed.length >= 3 && !tooLong

  // grow with the text, up to the CSS max-height
  useEffect(() => {
    const el = input.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [value])

  // focus back on the box when an answer finishes
  useEffect(() => {
    if (!busy) input.current?.focus()
  }, [busy])

  const submit = (event?: FormEvent) => {
    event?.preventDefault()
    if (!canSend) return
    onSend(trimmed)
    setValue('')
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      submit()
    }
  }

  return (
    <form className="input-area" onSubmit={submit}>
      <div className="input-container">
        <label htmlFor="question" className="visually-hidden">
          Ask a question
        </label>
        <textarea
          id="question"
          ref={input}
          className="chat-input"
          placeholder={placeholder}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={onKeyDown}
          disabled={disabled}
          rows={1}
          maxLength={MAX_QUESTION_LENGTH + 50}
          aria-describedby="question-hint"
          aria-invalid={tooLong}
        />
        {busy ? (
          <button type="button" className="send-btn stop" onClick={onStop} aria-label="Stop answer">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <rect x="6" y="6" width="12" height="12" rx="2" />
            </svg>
          </button>
        ) : (
          <button type="submit" className="send-btn" disabled={!canSend} aria-label="Send question">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
            </svg>
          </button>
        )}
      </div>
      <p id="question-hint" className={`input-hint ${tooLong ? 'over-limit' : ''}`}>
        {tooLong
          ? `Please shorten your question (${value.length}/${MAX_QUESTION_LENGTH} characters).`
          : 'Enter to send · Shift+Enter for a new line'}
      </p>
    </form>
  )
}
