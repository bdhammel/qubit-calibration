import { create } from 'zustand'

export const SEGMENT_COLORS = [
  '#4fc3f7', // light blue
  '#f48fb1', // pink
  '#a5d6a7', // green
  '#ffe082', // amber
  '#ce93d8', // purple
]

const DEFAULT_PULSE = {
  omega_mhz: 10.0,   // MHz
  delta_mhz: 0.0,    // MHz
  duration_ns: 50.0, // ns
  phase_rad: 0.0,    // rad
}

let _nextId = 1
const newId = () => String(_nextId++)

export const useStore = create((set, get) => ({
  pulses: [{ id: newId(), ...DEFAULT_PULSE }],

  // simulation result
  trajectory: null,   // [[x, y, z], ...]
  t_ns: [],           // [t0, t1, ...]  ns
  segments: [],       // [{ label, color, start, end }, ...]

  // playback
  isPlaying: false,
  playhead: 0,        // index into trajectory

  // ── pulse actions ──────────────────────────────────────────────────────────

  addPulse: () =>
    set(s => ({ pulses: [...s.pulses, { id: newId(), ...DEFAULT_PULSE }] })),

  removePulse: (id) =>
    set(s => ({ pulses: s.pulses.filter(p => p.id !== id) })),

  updatePulse: (id, updates) =>
    set(s => ({ pulses: s.pulses.map(p => p.id === id ? { ...p, ...updates } : p) })),

  reorderPulses: (newOrder) => set({ pulses: newOrder }),

  // ── simulation result ──────────────────────────────────────────────────────

  setSimResult: ({ trajectory, t_ns, segments }) =>
    set({ trajectory, t_ns, segments, playhead: 0 }),

  // ── playback ───────────────────────────────────────────────────────────────

  setPlaying: (isPlaying) => set({ isPlaying }),

  setPlayhead: (playhead) => set({ playhead }),

  stepForward: () => {
    const { playhead, segments, trajectory } = get()
    if (!trajectory) return
    const nextSeg = segments.find(s => s.end > playhead)
    const target = nextSeg ? nextSeg.end : trajectory.length - 1
    set({ playhead: target, isPlaying: false })
  },

  stepBack: () => {
    const { playhead, segments } = get()
    const prevSeg = [...segments].reverse().find(s => s.start < playhead)
    const target = prevSeg ? prevSeg.start : 0
    set({ playhead: target, isPlaying: false })
  },

  reset: () => set({ playhead: 0, isPlaying: false }),
}))
