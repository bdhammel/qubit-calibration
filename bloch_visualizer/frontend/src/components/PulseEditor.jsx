import {
  DndContext,
  closestCenter,
  PointerSensor,
  useSensor,
  useSensors,
} from '@dnd-kit/core'
import {
  SortableContext,
  horizontalListSortingStrategy,
  arrayMove,
} from '@dnd-kit/sortable'
import { useStore } from '../store'
import PulseTile from './PulseTile'

export default function PulseEditor() {
  const pulses      = useStore(s => s.pulses)
  const addPulse    = useStore(s => s.addPulse)
  const reorderPulses = useStore(s => s.reorderPulses)

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 8 } }),
  )

  function handleDragEnd({ active, over }) {
    if (!over || active.id === over.id) return
    const from = pulses.findIndex(p => p.id === active.id)
    const to   = pulses.findIndex(p => p.id === over.id)
    reorderPulses(arrayMove(pulses, from, to))
  }

  return (
    <div style={{ display: 'flex', alignItems: 'flex-start', gap: '10px' }}>
      {/* qubit wire label */}
      <span style={{ color: '#556', fontSize: '13px', paddingTop: '32px', whiteSpace: 'nowrap' }}>
        |0⟩ ──
      </span>

      {/* sortable tiles */}
      <div style={{ display: 'flex', gap: '10px', overflowX: 'auto', paddingBottom: '4px', flex: 1 }}>
        <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
          <SortableContext items={pulses.map(p => p.id)} strategy={horizontalListSortingStrategy}>
            {pulses.map((pulse, i) => (
              <PulseTile key={pulse.id} pulse={pulse} index={i} />
            ))}
          </SortableContext>
        </DndContext>
      </div>

      {/* add button */}
      <button onClick={addPulse} style={addBtnStyle} title="Add pulse segment">
        +
      </button>
    </div>
  )
}

const addBtnStyle = {
  flexShrink: 0,
  marginTop: '24px',
  width: '36px',
  height: '36px',
  background: '#1a2035',
  border: '1px dashed #334',
  borderRadius: '6px',
  color: '#667',
  fontSize: '22px',
  cursor: 'pointer',
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'center',
  lineHeight: 1,
}
