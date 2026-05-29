import { useEffect, useState } from 'react'
import { useStore } from './store'
import { simulateDebounced } from './api'
import PulseEditor from './components/PulseEditor'
import PlaybackControls from './components/PlaybackControls'
import BlochSphere from './components/BlochSphere'

export default function App() {
  const pulses      = useStore(s => s.pulses)
  const setSimResult = useStore(s => s.setSimResult)
  const [error, setError]   = useState(null)

  // re-simulate whenever the pulse list changes
  useEffect(() => {
    const payload = pulses.map(({ id, ...rest }) => rest)
    simulateDebounced(
      payload,
      result => { setSimResult(result); setError(null) },
      err    => setError(err.message),
    )
  }, [pulses])

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100vh', overflow: 'hidden' }}>
      {/* header */}
      <div style={headerStyle}>
        <span style={{ color: '#4fc3f7', fontSize: '13px', fontWeight: 600, letterSpacing: '0.04em' }}>
          BLOCH SPHERE VISUALIZER
        </span>
        <span style={{ color: '#334', fontSize: '12px' }}>
          Rabi Oscillation — rotating frame
        </span>
      </div>

      {/* backend error banner */}
      {error && (
        <div style={errorBannerStyle}>
          ⚠ Backend unreachable: {error}.&nbsp;
          <code style={{ opacity: 0.7 }}>cd backend && uvicorn main:app --reload</code>
        </div>
      )}

      {/* pulse editor + playback controls */}
      <div style={controlPanelStyle}>
        <PulseEditor />
        <PlaybackControls />
      </div>

      {/* 3D sphere — takes remaining height */}
      <div style={{ flex: 1, minHeight: 0 }}>
        <BlochSphere />
      </div>
    </div>
  )
}

const headerStyle = {
  display: 'flex',
  justifyContent: 'space-between',
  alignItems: 'center',
  padding: '10px 20px',
  background: '#10121e',
  borderBottom: '1px solid #1e2440',
}

const errorBannerStyle = {
  padding: '6px 20px',
  background: '#1a0e0e',
  color: '#f48fb1',
  fontSize: '12px',
  borderBottom: '1px solid #3a1a1a',
}

const controlPanelStyle = {
  padding: '14px 20px 12px',
  background: '#10121e',
  borderBottom: '1px solid #1e2440',
  flexShrink: 0,
}
