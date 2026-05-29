import { useStore } from '../store'

export default function PlaybackControls() {
  const isPlaying  = useStore(s => s.isPlaying)
  const trajectory = useStore(s => s.trajectory)
  const playhead   = useStore(s => s.playhead)
  const setPlaying = useStore(s => s.setPlaying)
  const reset      = useStore(s => s.reset)
  const stepForward = useStore(s => s.stepForward)
  const stepBack   = useStore(s => s.stepBack)

  const total    = trajectory?.length ?? 0
  const progress = total > 1 ? playhead / (total - 1) : 0
  const disabled = total === 0

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginTop: '10px' }}>
      <div style={{ display: 'flex', gap: '4px' }}>
        <Btn onClick={reset}       disabled={disabled} title="Reset">⏮</Btn>
        <Btn onClick={stepBack}    disabled={disabled} title="Previous segment">⏪</Btn>
        <Btn
          onClick={() => setPlaying(!isPlaying)}
          disabled={disabled}
          title={isPlaying ? 'Pause' : 'Play'}
          primary
        >
          {isPlaying ? '⏸' : '▶'}
        </Btn>
        <Btn onClick={stepForward} disabled={disabled} title="Next segment">⏩</Btn>
      </div>

      {/* progress bar */}
      <div style={{ flex: 1, height: '4px', background: '#1e2440', borderRadius: '2px', overflow: 'hidden' }}>
        <div
          style={{
            height: '100%',
            width: `${progress * 100}%`,
            background: '#4fc3f7',
            borderRadius: '2px',
            transition: 'width 0.05s linear',
          }}
        />
      </div>

      {/* time readout */}
      {trajectory && (
        <span style={{ color: '#445', fontSize: '11px', whiteSpace: 'nowrap' }}>
          {useStore.getState().t_ns[playhead]?.toFixed(1) ?? '0.0'} ns
        </span>
      )}
    </div>
  )
}

function Btn({ children, onClick, disabled, title, primary }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      style={{
        background: primary ? '#1d3a5f' : '#151826',
        border: '1px solid #2a3055',
        borderRadius: '5px',
        color: disabled ? '#333' : primary ? '#4fc3f7' : '#8899bb',
        cursor: disabled ? 'default' : 'pointer',
        fontSize: '14px',
        padding: '4px 10px',
        lineHeight: 1.4,
      }}
    >
      {children}
    </button>
  )
}
