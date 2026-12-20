import type { ConnectionStatus } from '../hooks/useMeta'

const LABELS: Record<ConnectionStatus, string> = {
  ready: 'Online',
  connecting: 'Connecting…',
  offline: 'Server offline',
}

interface Props {
  status: ConnectionStatus
  canClear: boolean
  onClear: () => void
  onReconnect: () => void
}

export function Header({ status, canClear, onClear, onReconnect }: Props) {
  return (
    <header className="header">
      <div className="header-logo">
        <div className="logo-icon" aria-hidden="true">
          🏠
        </div>
        <div>
          <div className="header-title">HousingMind</div>
          <div className="header-subtitle">Indian housing prices, answered from real listings</div>
        </div>
      </div>
      <div className="header-right">
        {canClear && (
          <button type="button" className="clear-btn" onClick={onClear}>
            New chat
          </button>
        )}
        <div
          className={`status-badge ${status === 'ready' ? 'ready' : status === 'connecting' ? 'loading' : 'error'}`}
          role="status"
          aria-live="polite"
        >
          <span className="status-dot" aria-hidden="true" />
          {LABELS[status]}
        </div>
        {status === 'offline' && (
          <button type="button" className="clear-btn" onClick={onReconnect}>
            Retry
          </button>
        )}
      </div>
    </header>
  )
}
