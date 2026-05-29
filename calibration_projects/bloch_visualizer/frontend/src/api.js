const BASE = 'http://localhost:8000'

let _debounceTimer = null

export async function simulate(pulses) {
  const resp = await fetch(`${BASE}/simulate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ experiment: 'rabi', pulses }),
  })
  if (!resp.ok) throw new Error(`Simulate failed: ${resp.status}`)
  return resp.json()
}

export function simulateDebounced(pulses, onResult, onError, delayMs = 150) {
  clearTimeout(_debounceTimer)
  _debounceTimer = setTimeout(() => {
    simulate(pulses).then(onResult).catch(onError ?? console.error)
  }, delayMs)
}
