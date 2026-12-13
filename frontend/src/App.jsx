import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import EngineDetail from './components/EngineDetail'
import FleetTable from './components/FleetTable'
import { AccuracyChart, ModelTable } from './components/ModelPanel'
import { STATUS_HINT, STATUS_LABEL, STATUS_ORDER } from './theme'

export default function App() {
  const [fleet, setFleet] = useState(null)
  const [config, setConfig] = useState(null)
  const [error, setError] = useState(null)
  const [statusFilter, setStatusFilter] = useState(null)
  const [selectedId, setSelectedId] = useState(null)
  const [engine, setEngine] = useState(null)
  const [loadingEngine, setLoadingEngine] = useState(false)

  useEffect(() => {
    Promise.all([api.fleet(), api.config()])
      .then(([f, c]) => {
        setFleet(f); setConfig(c)
        setSelectedId(f.engines[0]?.engine_id ?? null)   // open the highest-risk engine first
      })
      .catch((e) => setError(e.message))
  }, [])

  useEffect(() => {
    if (selectedId == null) return
    let cancelled = false
    setLoadingEngine(true)
    api.engine(selectedId)
      .then((e) => { if (!cancelled) setEngine(e) })
      .catch((e) => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setLoadingEngine(false) })
    return () => { cancelled = true }
  }, [selectedId])

  const select = useCallback((id) => { if (id != null) setSelectedId(id) }, [])

  const total = fleet ? fleet.engines.length : 0

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-logo">
            <svg width="20" height="20" viewBox="0 0 32 32" aria-hidden="true"><path d="M5 21l6-9 5 5 5-10 6 14" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" /></svg>
          </div>
          <div>
            <h1>FactoryTwin AI</h1>
            <p>Predictive maintenance and remaining-useful-life engine · NASA C-MAPSS {config?.dataset ?? ''}</p>
          </div>
        </div>
        <span className="api-pill"><span className={`dot ${error ? 'off' : ''}`} />{error ? 'API unreachable' : fleet ? `API connected · ${total} engines` : 'Connecting…'}</span>
      </header>

      {error && (
        <div className="error">
          Couldn't load data from the API ({error}). Make sure the backend is running: <code>uvicorn app.main:app --port 8000</code> in the backend folder.
        </div>
      )}

      {fleet && (
        <>
          <section className="kpis">
            {STATUS_ORDER.map((s) => (
              <button key={s} className={`kpi ${statusFilter === s ? 'active' : ''}`}
                onClick={() => setStatusFilter(statusFilter === s ? null : s)} aria-pressed={statusFilter === s}>
                <span className="kpi-label"><span className={`badge ${s}`}>{STATUS_LABEL[s]}</span></span>
                <span className="kpi-value num">{fleet.counts[s]}</span>
                <span className="kpi-sub">{STATUS_HINT[s]} · {Math.round((fleet.counts[s] / total) * 100)}% of fleet</span>
              </button>
            ))}
          </section>

          <section className="layout">
            <FleetTable engines={fleet.engines} statusFilter={statusFilter} selectedId={selectedId} onSelect={select} />
            <EngineDetail engine={engine} config={config} loading={loadingEngine} />
          </section>

          <section className="bottom">
            <ModelTable models={config?.models} />
            <AccuracyChart engines={fleet.engines} onSelect={select} />
          </section>

          <p className="footer">
            Models: LSTM with MC-Dropout and conformal calibration (RUL and 90% range), XGBoost and SHAP (explanations),
            autoencoder (health index). API docs: <a href="/docs" target="_blank" rel="noreferrer">/docs</a>
          </p>
        </>
      )}
    </div>
  )
}
