import { useRef } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { OrbitControls, Line, Html } from '@react-three/drei'
import { DoubleSide } from 'three'
import { useStore } from '../store'

// ── coordinate mapping ─────────────────────────────────────────────────────
// Bloch sphere uses z-up convention (|0⟩ at +z, |1⟩ at -z).
// Three.js uses y-up. Mapping: Bloch (bx, by, bz) → Three.js (bx, bz, by)
const b2t = ([bx, by, bz]) => [bx, bz, by]

// ── precomputed geometry ───────────────────────────────────────────────────
const N = 96
function ring(makePt) {
  return Array.from({ length: N + 1 }, (_, i) => {
    const θ = (i / N) * 2 * Math.PI
    return makePt(Math.cos(θ), Math.sin(θ))
  })
}
// Bloch XY plane (equator) → Three.js XZ plane
const EQUATOR   = ring((c, s) => [c, 0, s])
// Bloch XZ plane → Three.js XY plane
const MERIDIAN1 = ring((c, s) => [c, s, 0])
// Bloch YZ plane → Three.js YZ plane
const MERIDIAN2 = ring((c, s) => [0, s, c])

const AXIS_LEN = 1.25
const AXES = [
  { pts: [[-AXIS_LEN, 0, 0], [AXIS_LEN, 0, 0]], color: '#e57373' },  // Bloch x
  { pts: [[0, 0, -AXIS_LEN], [0, 0, AXIS_LEN]], color: '#81c784' },  // Bloch y (→ Three.js z)
  { pts: [[0, -AXIS_LEN, 0], [0, AXIS_LEN, 0]], color: '#64b5f6' },  // Bloch z (→ Three.js y)
]

// ── BlochScene (must be inside Canvas) ────────────────────────────────────
function BlochScene() {
  const trajectory = useStore(s => s.trajectory)
  const segments   = useStore(s => s.segments)
  const playhead   = useStore(s => s.playhead)
  const dotRef     = useRef()

  useFrame((_, delta) => {
    const st = useStore.getState()
    if (!st.isPlaying || !st.trajectory) return

    // advance ~3 seconds for full playthrough
    const speed = st.trajectory.length / 3.0
    const next = Math.floor(st.playhead + speed * delta)
    if (next >= st.trajectory.length - 1) {
      st.setPlayhead(st.trajectory.length - 1)
      st.setPlaying(false)
    } else {
      st.setPlayhead(next)
    }
  })

  // dot position
  const dotPos = trajectory
    ? b2t(trajectory[Math.min(playhead, trajectory.length - 1)])
    : [0, 1, 0]

  return (
    <>
      {/* lighting */}
      <ambientLight intensity={0.6} />
      <directionalLight position={[4, 6, 4]} intensity={0.8} />

      {/* translucent sphere shell */}
      <mesh>
        <sphereGeometry args={[1, 48, 48]} />
        <meshStandardMaterial
          color="#1a2140"
          transparent
          opacity={0.18}
          side={DoubleSide}
        />
      </mesh>

      {/* equatorial disc */}
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <circleGeometry args={[1, 64]} />
        <meshStandardMaterial color="#141c33" transparent opacity={0.35} side={DoubleSide} />
      </mesh>

      {/* wireframe rings */}
      <Line points={EQUATOR}   color="#334466" lineWidth={1} />
      <Line points={MERIDIAN1} color="#334466" lineWidth={1} />
      <Line points={MERIDIAN2} color="#334466" lineWidth={1} />

      {/* axes */}
      {AXES.map(({ pts, color }, i) => (
        <Line key={i} points={pts} color={color} lineWidth={1.5} />
      ))}

      {/* axis labels */}
      <Html position={[AXIS_LEN + 0.2, 0, 0]} center style={labelStyle}>x</Html>
      <Html position={[0, 0, AXIS_LEN + 0.2]} center style={labelStyle}>y</Html>
      <Html position={[0, AXIS_LEN + 0.2, 0]} center style={{ ...labelStyle, color: '#aac8ff' }}>|0⟩</Html>
      <Html position={[0, -AXIS_LEN - 0.2, 0]} center style={{ ...labelStyle, color: '#aac8ff' }}>|1⟩</Html>

      {/* trajectory arcs (one per pulse segment) */}
      {trajectory && segments.map(seg => {
        const pts = trajectory
          .slice(seg.start, seg.end + 1)
          .map(b2t)
        if (pts.length < 2) return null
        return (
          <Line
            key={seg.label}
            points={pts}
            color={seg.color}
            lineWidth={2.5}
          />
        )
      })}

      {/* state dot */}
      <mesh ref={dotRef} position={dotPos}>
        <sphereGeometry args={[0.048, 20, 20]} />
        <meshStandardMaterial color="#ffffff" emissive="#8888cc" emissiveIntensity={0.5} />
      </mesh>
    </>
  )
}

const labelStyle = {
  color: '#8899bb',
  fontSize: '13px',
  fontFamily: 'monospace',
  userSelect: 'none',
  pointerEvents: 'none',
}

// ── public component ───────────────────────────────────────────────────────
export default function BlochSphere() {
  return (
    <Canvas
      camera={{ position: [2.2, 1.4, 2.2], fov: 42 }}
      style={{ background: '#0d0f18' }}
    >
      <OrbitControls enablePan={false} minDistance={2} maxDistance={6} />
      <BlochScene />
    </Canvas>
  )
}
