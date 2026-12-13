import {
  CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { STATUS_LABEL, STATUS_ORDER, useThemeColors } from '../theme'

export function ModelTable({ models }) {
  if (!models?.length) return <div className="card"><h2>Model comparison</h2><p className="muted">results_FD001.csv not found in backend/models.</p></div>
  const best = Math.min(...models.map((m) => m.RMSE))
  return (
    <div className="card">
      <h2>Model comparison</h2>
      <p className="sub">Test set: 100 NASA engines, error in cycles. Lower is better on every column.</p>
      <table className="models">
        <thead><tr><th>Model</th><th className="num">RMSE</th><th className="num">MAE</th><th className="num">NASA score</th></tr></thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.model} className={m.RMSE === best ? 'best' : ''}>
              <td>{m.model}{m.RMSE === best ? ' · best' : ''}</td>
              <td className="num">{m.RMSE.toFixed(2)}</td>
              <td className="num">{m.MAE.toFixed(2)}</td>
              <td className="num">{Math.round(m['NASA score'])}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="sub" style={{ marginTop: 10, marginBottom: 0 }}>
        NASA score penalises late predictions (overestimating life) more than early ones.
      </p>
    </div>
  )
}

export function AccuracyChart({ engines, onSelect }) {
  const colors = useThemeColors()
  const withTruth = engines.filter((e) => e.true_rul != null)
  if (!withTruth.length) return null
  const axis = { stroke: colors['text-3'], fontSize: 11, tickLine: false }
  return (
    <div className="card">
      <h2>Predicted vs actual RUL</h2>
      <p className="sub">Each dot is an engine; on the diagonal = perfect. Click a dot to open it.</p>
      <ResponsiveContainer width="100%" height={250}>
        <ScatterChart margin={{ top: 6, right: 10, bottom: 14, left: -10 }}>
          <CartesianGrid stroke={colors.grid} />
          <XAxis type="number" dataKey="true_rul" name="Actual" domain={[0, 150]} {...axis}
            label={{ value: 'Actual RUL (NASA)', position: 'insideBottom', offset: -8, fill: colors['text-2'], fontSize: 11 }} />
          <YAxis type="number" dataKey="rul_pred" name="Predicted" domain={[0, 150]} {...axis} />
          <ZAxis range={[36, 36]} />
          <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 150, y: 150 }]} stroke={colors['text-3']} strokeDasharray="4 3" />
          <Tooltip cursor={false} content={({ active, payload }) => {
            if (!active || !payload?.length) return null
            const e = payload[0].payload
            return (
              <div style={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 8, padding: '6px 10px', fontSize: 12 }}>
                <b>Engine #{e.engine_id}</b> · {STATUS_LABEL[e.status]}<br />predicted {Math.round(e.rul_pred)} · actual {e.true_rul}
              </div>
            )
          }} />
          {STATUS_ORDER.map((s) => (
            <Scatter key={s} name={STATUS_LABEL[s]} data={withTruth.filter((e) => e.status === s)}
              fill={colors[s.toLowerCase()]} stroke={colors.surface} strokeWidth={1.5}
              onClick={(p) => onSelect(p.engine_id ?? p.payload?.engine_id)} cursor="pointer" isAnimationActive={false} />
          ))}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}
