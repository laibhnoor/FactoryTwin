import { useEffect, useState } from 'react'

const VARS = ['accent', 'band', 'grid', 'text', 'text-2', 'text-3', 'surface', 'border',
  'critical', 'warning', 'watch', 'healthy']

function read() {
  const cs = getComputedStyle(document.documentElement)
  return Object.fromEntries(VARS.map((v) => [v, cs.getPropertyValue(`--${v}`).trim()]))
}

// Chart libraries need real colour values, so read the CSS variables (and re-read on light/dark switch).
export function useThemeColors() {
  const [colors, setColors] = useState(read)
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const update = () => setColors(read())
    mq.addEventListener('change', update)
    return () => mq.removeEventListener('change', update)
  }, [])
  return colors
}

export const STATUS_ORDER = ['CRITICAL', 'WARNING', 'WATCH', 'HEALTHY']
export const STATUS_LABEL = { CRITICAL: 'Critical', WARNING: 'Warning', WATCH: 'Watch', HEALTHY: 'Healthy' }
export const STATUS_HINT = {
  CRITICAL: 'Maintain now',
  WARNING: 'Schedule maintenance',
  WATCH: 'Abnormal behaviour',
  HEALTHY: 'No action needed',
}
