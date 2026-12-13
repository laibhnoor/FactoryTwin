import { useEffect, useMemo, useState } from 'react'
import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { STATUS_LABEL, useThemeColors } from '../theme'

function actionText(e, policy) {
  switch (e.status) {
    case 'CRITICAL':
      return <><strong>Maintain now.</strong> Even the optimistic estimate leaves only {Math.round(e.rul_upper)} cycles; the cautious estimate is {Math.round(e.rul_lower)}.</>
    case 'WARNING':
      return <><strong>Schedule maintenance within {e.maintain_within_cycles} cycles.</strong> That's the cautious RUL estimate ({Math.round(e.rul_lower)}) minus a {policy?.buffer ?? 10}-cycle safety buffer.</>
    case 'WATCH':
      return <><strong>Inspect.</strong> Remaining life still looks fine, but the sensors no longer look like a healthy engine.</>
    default:
      return <><strong>No action needed.</strong> Predicted remaining life is comfortably above the {policy?.warning ?? 50}-cycle warning level.</>
  }
}

function rolling(values, w = 10) {
  return values.map((_, i) => {
    const s = values.slice(Math.max(0, i - w + 1), i + 1)
    return s.reduce((a, b) => a + b, 0) / s.length
  })
}

function ChartTooltip({ active, payload, label, unit = '' }) {
  if (!active || !payload?.length) return null
  return (
    <div style={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', fontSize: 12 }}>
      <div style={{ color: 'var(--text-2)' }}>Cycle {label}</div>
      {payload.map((p) => (
        <div key={p.dataKey}><span style={{ color: p.color }}>●</span> {p.name}: <b>{Number(p.value).toFixed(2)}</b>{unit}</div>
      ))}
    </div>
  )
}

function Drivers({ items, colors }) {
  const top = [...items].sort((a, b) => Math.abs(b.impact_cycles) - Math.abs(a.impact_cycles)).slice(0, 6)
  const max = Math.max(...top.map((d) => Math.abs(d.impact_cycles)), 1)
  return (
    <div className="drivers">
      {top.map((d) => (
        <div className="driver" key={d.sensor}>
          <div className="name" title={d.name}><b>{d.sensor}</b>{d.name}</div>
          <div>
            <div className="bar" style={{
              width: `${(Math.abs(d.impact_cycles) / max) * 100}%`,
              background: d.impact_cycles < 0 ? colors.warning : colors.accent,
            }} />
          </div>
          <div className="val num">{d.impact_cycles > 0 ? '+' : ''}{d.impact_cycles.toFixed(1)}</div>
        </div>
      ))}
    </div>
  )
}

export default function EngineDetail({ engine, config, loading }) {
  const colors = useThemeColors()
  const sensors = config?.sensors ?? []
  const defaultSensor = engine?.top_drivers?.find((d) => d.sensor !== 'cycle')?.sensor ?? sensors[0]?.sensor
  const [sensor, setSensor] = useState(defaultSensor)
  useEffect(() => { setSensor(defaultSensor) }, [engine?.engine_id, defaultSensor])

  const data = useMemo(() => {
    if (!engine?.history) return []
    const h = engine.history
    const s = h.sensors[sensor] ?? []
    const sm = rolling(s)
    return h.cycle.map((c, i) => ({ cycle: c, rul: h.rul_pred[i], hi: h.health_index[i], s: s[i], sm: sm[i] }))
  }, [engine, sensor])

  if (!engine) return <div className="card empty">{loading ? 'Loading engine…' : 'Select an engine'}</div>

  const thr = config?.health_index_threshold
  const axis = { stroke: colors['text-3'], fontSize: 11, tickLine: false }
  const sensorName = sensors.find((s) => s.sensor === sensor)?.name

  return (
    <div className="card" style={{ opacity: loading ? 0.6 : 1 }}>
      <div className="detail-head">
        <div>
          <h2>Engine #{engine.engine_id}</h2>
          <p className="sub" style={{ margin: 0 }}>{engine.cycles_observed} cycles of sensor history</p>
        </div>
        <span className={`badge ${engine.status}`}>{STATUS_LABEL[engine.status]}</span>
      </div>

      <div className={`action ${engine.status}`}>{actionText(engine, config?.policy)}</div>

      <div className="stats">
        <div className="stat"><div className="l">Predicted RUL</div><div className="v num">{Math.round(engine.rul_pred)}</div><div className="s">cycles (LSTM)</div></div>
        <div className="stat"><div className="l">90% range</div><div className="v num">{Math.round(engine.rul_lower)}–{Math.round(engine.rul_upper)}</div><div className="s">MC-Dropout + conformal</div></div>
        <div className="stat"><div className="l">Health index</div><div className="v num">{engine.health_index.toFixed(2)}</div><div className="s">alarm above {thr?.toFixed(2)}</div></div>
        <div className="stat"><div className="l">Actual RUL (NASA)</div><div className="v num">{engine.true_rul ?? '–'}</div><div className="s">ground truth, for checking</div></div>
      </div>

      <div className="charts">
        <div className="chart-box">
          <h3>Predicted remaining life over time</h3>
          <p className="sub">LSTM prediction at every cycle</p>
          <ResponsiveContainer width="100%" height={190}>
            <LineChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: -18 }}>
              <CartesianGrid stroke={colors.grid} vertical={false} />
              <XAxis dataKey="cycle" {...axis} />
              <YAxis {...axis} domain={[0, 140]} />
              <ReferenceLine y={config?.policy?.warning ?? 50} stroke={colors.warning} strokeDasharray="4 3" />
              <ReferenceLine y={config?.policy?.critical ?? 20} stroke={colors.critical} strokeDasharray="4 3" />
              <Tooltip content={<ChartTooltip unit=" cyc" />} />
              <Line dataKey="rul" name="Predicted RUL" stroke={colors.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-box">
          <h3>Health index (anomaly score)</h3>
          <p className="sub">Autoencoder reconstruction error · dashed = alarm line</p>
          <ResponsiveContainer width="100%" height={190}>
            <LineChart data={data} margin={{ top: 6, right: 8, bottom: 0, left: -18 }}>
              <CartesianGrid stroke={colors.grid} vertical={false} />
              <XAxis dataKey="cycle" {...axis} />
              <YAxis {...axis} domain={[0, (max) => Math.max(max, (thr ?? 0) * 1.6)]} tickFormatter={(v) => v.toFixed(1)} />
              {thr && <ReferenceLine y={thr} stroke={colors.critical} strokeDasharray="4 3" />}
              <Tooltip content={<ChartTooltip />} />
              <Line dataKey="hi" name="Health index" stroke={colors.warning} strokeWidth={2} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="chart-box" style={{ marginBottom: 16 }}>
        <div className="chart-head">
          <div>
            <h3>Sensor trend</h3>
            <p className="sub" style={{ margin: 0 }}>{sensorName} · raw reading and 10-cycle average</p>
          </div>
          <select value={sensor} onChange={(e) => setSensor(e.target.value)} aria-label="Sensor">
            {sensors.map((s) => <option key={s.sensor} value={s.sensor}>{s.sensor} · {s.name}</option>)}
          </select>
        </div>
        <ResponsiveContainer width="100%" height={180}>
          <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -8 }}>
            <CartesianGrid stroke={colors.grid} vertical={false} />
            <XAxis dataKey="cycle" {...axis} />
            <YAxis {...axis} domain={['auto', 'auto']} width={56} tickFormatter={(v) => Number(v).toFixed(1)} />
            <Tooltip content={<ChartTooltip />} />
            <Line dataKey="s" name="Reading" stroke={colors.band} strokeWidth={1.2} dot={false} isAnimationActive={false} />
            <Line dataKey="sm" name="10-cycle avg" stroke={colors.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="charts" style={{ marginBottom: 0 }}>
        <div className="chart-box">
          <h3>Why this prediction</h3>
          <p className="sub">SHAP impact on RUL in cycles · orange shortens life, blue extends it</p>
          <Drivers items={engine.sensor_contributions ?? engine.top_drivers} colors={colors} />
        </div>
        <div className="chart-box">
          <h3>Abnormal sensors</h3>
          <p className="sub">Reconstruction error vs a healthy engine (last 5 cycles)</p>
          {engine.abnormal_sensors.length ? (
            <div className="chips">
              {engine.abnormal_sensors.map((a) => (
                <span className="chip" key={a.sensor} title={a.name}><b>{a.sensor}</b> {a.name} · <b>{a.x_healthy}×</b></span>
              ))}
            </div>
          ) : <p className="muted" style={{ fontSize: 13, margin: 0 }}>All sensors within 3× healthy error.</p>}
        </div>
      </div>
    </div>
  )
}
