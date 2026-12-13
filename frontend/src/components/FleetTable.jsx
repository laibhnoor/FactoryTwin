import { useMemo, useState } from 'react'
import { STATUS_LABEL, STATUS_ORDER } from '../theme'

const MAX_RUL = 160

function RangeBar({ lo, mid, hi }) {
  const pct = (v) => `${Math.min(100, (v / MAX_RUL) * 100)}%`
  return (
    <div className="rangebar" title={`likely ${lo}–${hi} cycles`}>
      <div className="track" />
      <div className="span" style={{ left: pct(lo), width: `calc(${pct(hi)} - ${pct(lo)})` }} />
      <div className="pt" style={{ left: pct(mid) }} />
    </div>
  )
}

const SORTS = {
  risk: (a, b) => a.rul_lower - b.rul_lower,
  engine: (a, b) => a.engine_id - b.engine_id,
  health: (a, b) => b.health_index - a.health_index,
}

export default function FleetTable({ engines, statusFilter, selectedId, onSelect }) {
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('risk')

  const rows = useMemo(() => {
    let r = engines
    if (statusFilter) r = r.filter((e) => e.status === statusFilter)
    if (query.trim()) r = r.filter((e) => String(e.engine_id).includes(query.trim()))
    return [...r].sort(SORTS[sort])
  }, [engines, statusFilter, query, sort])

  return (
    <div className="card">
      <h2>Fleet</h2>
      <p className="sub">
        {statusFilter ? `${STATUS_LABEL[statusFilter]} engines` : 'All engines'} · {rows.length} shown · click a row for details
      </p>
      <div className="toolbar">
        <input placeholder="Search engine ID" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search engine ID" />
        <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort by">
          <option value="risk">Sort: highest risk</option>
          <option value="health">Sort: worst health index</option>
          <option value="engine">Sort: engine ID</option>
        </select>
      </div>
      <div className="table-wrap">
        <table className="fleet">
          <thead>
            <tr>
              <th>Engine</th>
              <th>Status</th>
              <th className="num">RUL</th>
              <th>90% range</th>
              <th className="num">Health idx</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((e) => (
              <tr key={e.engine_id} className={e.engine_id === selectedId ? 'selected' : ''} onClick={() => onSelect(e.engine_id)}>
                <td className="num">#{e.engine_id}</td>
                <td><span className={`badge ${e.status}`}>{STATUS_LABEL[e.status]}</span></td>
                <td className="num"><b>{Math.round(e.rul_pred)}</b> <span className="muted">cyc</span></td>
                <td><RangeBar lo={e.rul_lower} mid={e.rul_pred} hi={e.rul_upper} /></td>
                <td className="num">{e.health_index.toFixed(2)}{e.anomaly ? ' ⚠' : ''}</td>
              </tr>
            ))}
            {rows.length === 0 && (
              <tr><td colSpan={5} className="empty">No engines match</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export { STATUS_ORDER }
