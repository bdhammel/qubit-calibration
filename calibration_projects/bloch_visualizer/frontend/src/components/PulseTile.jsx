import { useSortable } from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'
import { useStore, SEGMENT_COLORS } from '../store'

const PARAMS = [
  { key: 'omega_mhz',   label: 'Ω',  unit: 'MHz', min: 0,    max: 50,       step: 0.5  },
  { key: 'delta_mhz',   label: 'Δ',  unit: 'MHz', min: -25,  max: 25,       step: 0.5  },
  { key: 'duration_ns', label: 't',  unit: 'ns',  min: 1,    max: 500,      step: 1    },
  { key: 'phase_rad',   label: 'φ',  unit: 'rad', min: 0,    max: 6.28318,  step: 0.05 },
]

export default function PulseTile({ pulse, index }) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } =
    useSortable({ id: pulse.id })
  const updatePulse = useStore(s => s.updatePulse)
  const removePulse = useStore(s => s.removePulse)
  const color = SEGMENT_COLORS[index % SEGMENT_COLORS.length]

  const style = {
    transform: CSS.Transform.toString(transform),
    transition,
    opacity: isDragging ? 0.45 : 1,
    flexShrink: 0,
    width: '210px',
    background: '#151826',
    border: '1px solid #2a2f4a',
    borderTop: `3px solid ${color}`,
    borderRadius: '6px',
    overflow: 'hidden',
  }

  return (
    <div ref={setNodeRef} style={style}>
      {/* drag handle */}
      <div
        {...attributes}
        {...listeners}
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '6px 10px 4px',
          cursor: 'grab',
          background: '#1a2035',
          userSelect: 'none',
        }}
      >
        <span style={{ color, fontSize: '11px', fontWeight: 600 }}>
          Pulse {index + 1}
        </span>
        <button
          onClick={() => removePulse(pulse.id)}
          style={removeBtnStyle}
          title="Remove pulse"
        >
          ✕
        </button>
      </div>

      {/* sliders */}
      <div style={{ padding: '8px 10px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
        {PARAMS.map(({ key, label, unit, min, max, step }) => (
          <div key={key}>
            <div style={rowHeaderStyle}>
              <span style={symStyle}>{label} <span style={unitStyle}>{unit}</span></span>
              <span style={valueStyle}>{formatVal(pulse[key], key)}</span>
            </div>
            <input
              type="range"
              min={min}
              max={max}
              step={step}
              value={pulse[key]}
              onChange={e => updatePulse(pulse.id, { [key]: parseFloat(e.target.value) })}
              style={{ width: '100%', accentColor: color, margin: 0 }}
            />
          </div>
        ))}
      </div>
    </div>
  )
}

function formatVal(v, key) {
  if (key === 'phase_rad') return v.toFixed(2)
  if (key === 'duration_ns') return v.toFixed(0)
  return v.toFixed(1)
}

const removeBtnStyle = {
  background: 'none',
  border: 'none',
  color: '#556',
  cursor: 'pointer',
  fontSize: '12px',
  padding: '0 2px',
  lineHeight: 1,
}

const rowHeaderStyle = {
  display: 'flex',
  justifyContent: 'space-between',
  alignItems: 'baseline',
  marginBottom: '1px',
}

const symStyle = {
  fontSize: '11px',
  color: '#8899bb',
}

const unitStyle = {
  fontSize: '10px',
  color: '#445',
}

const valueStyle = {
  fontSize: '11px',
  color: '#667',
  fontVariantNumeric: 'tabular-nums',
}
