"""Model service: loads the artefacts trained in the Kaggle notebooks and runs the full pipeline.

Pipeline for one engine's sensor history:
  raw sensors -> per-condition scaling -> (a) rolling features -> XGBoost (+ SHAP via pred_contribs)
                                         (b) last 30 cycles   -> LSTM with MC-Dropout -> RUL + conformal interval
                                         (c) per-cycle        -> autoencoder -> health index + abnormal sensors
  -> maintenance status (CRITICAL / WARNING / WATCH / HEALTHY)
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

OP_COLS = ["os1", "os2", "os3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + OP_COLS + SENSOR_COLS

SENSOR_NAMES = {
    "s1": "T2 fan inlet temp", "s2": "T24 LPC outlet temp", "s3": "T30 HPC outlet temp",
    "s4": "T50 LPT outlet temp", "s5": "P2 fan inlet pressure", "s6": "P15 bypass-duct pressure",
    "s7": "P30 HPC outlet pressure", "s8": "Nf physical fan speed", "s9": "Nc physical core speed",
    "s10": "epr engine pressure ratio", "s11": "Ps30 HPC static pressure", "s12": "phi fuel flow / Ps30",
    "s13": "NRf corrected fan speed", "s14": "NRc corrected core speed", "s15": "BPR bypass ratio",
    "s16": "farB burner fuel-air ratio", "s17": "htBleed bleed enthalpy", "s18": "Nf_dmd demanded fan speed",
    "s19": "PCNfR_dmd demanded corr. fan speed", "s20": "W31 HPT coolant bleed", "s21": "W32 LPT coolant bleed",
    "cycle": "operating age (cycles run)",
}


# ---------------------------------------------------------------- model definitions (must match the notebooks)
class LSTMRegressor(nn.Module):
    def __init__(self, n_feat, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class AE(nn.Module):
    def __init__(self, n, h=8, z=3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, z))
        self.dec = nn.Sequential(nn.Linear(z, h), nn.Tanh(), nn.Linear(h, n))

    def forward(self, x):
        return self.dec(self.enc(x))


# ---------------------------------------------------------------- feature engineering (same as notebook 1)
def make_features(df: pd.DataFrame, sensors, wins, slope_win=10) -> pd.DataFrame:
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    g = df.groupby("unit")
    feats = {"cycle": df.cycle}
    for s in sensors:
        feats[s] = df[s]
        for w in wins:
            feats[f"{s}_mean{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            feats[f"{s}_std{w}"] = g[s].transform(lambda x: x.rolling(w, min_periods=2).std()).fillna(0)
        t = df.cycle.astype(float)
        mx = g[s].transform(lambda x: x.rolling(slope_win, min_periods=2).mean())
        mt = t.groupby(df.unit).transform(lambda x: x.rolling(slope_win, min_periods=2).mean())
        mxt = (df[s] * t).groupby(df.unit).transform(lambda x: x.rolling(slope_win, min_periods=2).mean())
        mtt = (t * t).groupby(df.unit).transform(lambda x: x.rolling(slope_win, min_periods=2).mean())
        feats[f"{s}_slope{slope_win}"] = ((mxt - mx * mt) / (mtt - mt ** 2)).replace([np.inf, -np.inf], np.nan).fillna(0)
    return pd.concat([df[["unit"]], pd.DataFrame(feats)], axis=1)


class ModelService:
    def __init__(self, fd: str = "FD001", mc_passes: int = 100):
        self.fd = fd
        self.mc_passes = mc_passes
        self.device = "cpu"
        self._load()
        self.fleet_cache: dict | None = None

    # ------------------------------------------------------------ loading
    def _load(self):
        missing = [f for f in self.required_files() if not (MODELS_DIR / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing model files in {MODELS_DIR}: {missing}. Copy them from your Kaggle notebook outputs.")
        prep = joblib.load(MODELS_DIR / f"preprocessing_{self.fd}.joblib")
        self.sensors = prep["sensors"]
        self.features = prep["features"]
        self.cond_scalers = prep["cond_scalers"]
        self.kmeans = prep["kmeans"]
        self.rul_cap = prep["rul_cap"]
        self.window = prep["window"]
        self.roll_wins = prep["roll_wins"]

        dc = joblib.load(MODELS_DIR / f"decision_config_{self.fd}.joblib")
        self.ae_thr = float(dc["ae_threshold"])
        self.ewma_span = int(dc["ewma_span"])
        self.persist = int(dc["persist"])
        self.healthy_err = pd.Series(dc["healthy_sensor_error"])
        self.q_mc = float(dc["conformal"]["q_mc"])
        self.sd_floor = float(dc["conformal"]["sd_floor"])
        self.alpha = float(dc["conformal"]["alpha"])
        self.policy = dc["policy"]

        self.booster = xgb.Booster()
        self.booster.load_model(str(MODELS_DIR / f"xgb_{self.fd}.json"))

        self.lstm = LSTMRegressor(len(self.sensors))
        self.lstm.load_state_dict(torch.load(MODELS_DIR / f"lstm_{self.fd}.pt", map_location="cpu"))
        self.lstm.eval()

        self.ae = AE(len(self.sensors))
        self.ae.load_state_dict(torch.load(MODELS_DIR / f"autoencoder_{self.fd}.pt", map_location="cpu"))
        self.ae.eval()

        res_path = MODELS_DIR / f"results_{self.fd}.csv"
        self.results = pd.read_csv(res_path, index_col=0) if res_path.exists() else None

    def required_files(self):
        fd = self.fd
        return [f"preprocessing_{fd}.joblib", f"decision_config_{fd}.joblib", f"xgb_{fd}.json",
                f"lstm_{fd}.pt", f"autoencoder_{fd}.pt"]

    # ------------------------------------------------------------ data
    def load_test_data(self):
        test = pd.read_csv(DATA_DIR / f"test_{self.fd}.txt", sep=r"\s+", header=None, names=COLS)
        rul_path = DATA_DIR / f"RUL_{self.fd}.txt"
        truth = None
        if rul_path.exists():
            r = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])
            truth = dict(zip(range(1, len(r) + 1), r.RUL.astype(int)))
        return test, truth

    def scale(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["cond"] = self.kmeans.predict(df[OP_COLS]) if self.kmeans is not None else 0
        df[self.sensors] = df[self.sensors].astype(float)
        for c, sc in self.cond_scalers.items():
            m = df.cond == c
            if m.any():
                df.loc[m, self.sensors] = sc.transform(df.loc[m, self.sensors])
        return df

    def _seq_windows(self, scaled_unit: pd.DataFrame, all_ends=False) -> np.ndarray:
        arr = scaled_unit[self.sensors].values.astype(np.float32)
        n = len(arr)
        pad = max(0, self.window - n)
        if pad:
            arr = np.vstack([np.repeat(arr[:1], pad, axis=0), arr])
        if not all_ends:
            return arr[-self.window:][None]
        # one window ending at every observed cycle (pad the start of the history)
        full = np.vstack([np.repeat(arr[:1], self.window - 1, axis=0), arr])
        return np.stack([full[i:i + self.window] for i in range(pad, pad + n)])

    # ------------------------------------------------------------ models
    def _mc_dropout(self, X: np.ndarray):
        """MC-Dropout: each engine's window is copied `mc_passes` times into one batch, so every copy gets its own
        random dropout mask. Seeding per engine makes results reproducible and independent of the other engines."""
        self.lstm.eval()
        for m in self.lstm.modules():
            if isinstance(m, nn.Dropout):
                m.train()
        self.lstm.lstm.train()
        mus, sds = [], []
        with torch.no_grad():
            for w in X:
                torch.manual_seed(42)
                batch = torch.tensor(w).unsqueeze(0).repeat(self.mc_passes, 1, 1)
                p = self.lstm(batch).numpy() * self.rul_cap
                mus.append(p.mean()); sds.append(p.std())
        self.lstm.eval()
        return np.array(mus), np.array(sds)

    def _lstm_point(self, X: np.ndarray):
        self.lstm.eval()
        with torch.no_grad():
            return self.lstm(torch.tensor(X)).numpy() * self.rul_cap

    def _ae_err(self, scaled: pd.DataFrame) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(scaled[self.sensors].values, dtype=torch.float32)
            return ((self.ae(x) - x) ** 2).numpy()

    def _status(self, lower: float, anomaly: bool) -> str:
        if lower <= self.policy["critical"]:
            return "CRITICAL"
        if lower <= self.policy["warning"]:
            return "WARNING"
        if anomaly:
            return "WATCH"
        return "HEALTHY"

    # ------------------------------------------------------------ main pipeline
    def analyse(self, raw: pd.DataFrame, truth: dict | None = None, detail: bool = False) -> list[dict]:
        """Run every model on one or more engines. `raw` has columns unit, cycle, os1-3, s1-s21."""
        raw = raw.sort_values(["unit", "cycle"]).reset_index(drop=True)
        scaled = self.scale(raw)
        feats = make_features(scaled, self.sensors, self.roll_wins)
        units = list(raw.unit.unique())

        # (a) XGBoost + exact SHAP values (pred_contribs) at the last cycle of each engine
        last_idx = feats.groupby("unit").tail(1).index
        dm = xgb.DMatrix(feats.loc[last_idx, self.features])
        xgb_pred = self.booster.predict(dm)
        contribs = self.booster.predict(dm, pred_contribs=True)[:, :-1]

        # (b) LSTM with MC-Dropout on the last window -> conformal interval
        X_last = np.concatenate([self._seq_windows(scaled[scaled.unit == u]) for u in units])
        mu, sd = self._mc_dropout(X_last)
        half = self.q_mc * np.maximum(sd, self.sd_floor)
        mu = np.clip(mu, 0, None)
        lo, hi = np.clip(mu - half, 0, None), np.clip(mu + half, 0, None)

        # (c) autoencoder health index
        err = self._ae_err(scaled)
        scaled["score"] = err.mean(1)
        scaled["HI"] = scaled.groupby("unit").score.transform(lambda s: s.ewm(span=self.ewma_span).mean())
        err_df = pd.DataFrame(err, columns=self.sensors)
        err_df["unit"] = scaled.unit.values

        out = []
        for i, u in enumerate(units):
            su = scaled[scaled.unit == u]
            above = (su.HI.values > self.ae_thr).astype(int)
            streak = int(np.cumprod(above[::-1]).sum())
            anomaly = streak >= self.persist
            st = self._status(lo[i], anomaly)

            sensor_contrib = pd.Series(contribs[i], index=self.features).groupby(lambda f: f.split("_")[0]).sum()
            drivers = sensor_contrib.sort_values().head(5)
            ratio = (err_df[err_df.unit == u].tail(5)[self.sensors].mean() / self.healthy_err[self.sensors])
            ratio = ratio.sort_values(ascending=False)

            rec = {
                "engine_id": int(u),
                "cycles_observed": int(su.cycle.max()),
                "rul_pred": round(float(mu[i]), 1),
                "rul_lower": round(float(lo[i]), 1),
                "rul_upper": round(float(hi[i]), 1),
                "rul_xgboost": round(float(max(xgb_pred[i], 0)), 1),
                "health_index": round(float(su.HI.iloc[-1]), 4),
                "anomaly": bool(anomaly),
                "status": st,
                "maintain_within_cycles": int(max(0, lo[i] - self.policy["buffer"])) if st in ("CRITICAL", "WARNING") else None,
                "top_drivers": [{"sensor": k, "name": SENSOR_NAMES.get(k, k), "impact_cycles": round(float(v), 2)}
                                for k, v in drivers.items()],
                "abnormal_sensors": [{"sensor": k, "name": SENSOR_NAMES[k], "x_healthy": round(float(v), 1)}
                                     for k, v in ratio.head(3).items() if v > 3],
                "true_rul": truth.get(int(u)) if truth else None,
            }
            if detail:
                X_all = self._seq_windows(su, all_ends=True)
                rul_hist = np.clip(self._lstm_point(X_all), 0, None)
                ru = raw[raw.unit == u]
                rec["history"] = {
                    "cycle": su.cycle.astype(int).tolist(),
                    "health_index": su.HI.round(4).tolist(),
                    "rul_pred": np.round(rul_hist, 1).tolist(),
                    "sensors": {s: ru[s].round(4).tolist() for s in self.sensors},
                }
                rec["sensor_contributions"] = [
                    {"sensor": k, "name": SENSOR_NAMES.get(k, k), "impact_cycles": round(float(v), 2)}
                    for k, v in sensor_contrib.sort_values().items()]
                rec["all_sensor_abnormality"] = [
                    {"sensor": k, "name": SENSOR_NAMES[k], "x_healthy": round(float(v), 2)} for k, v in ratio.items()]
            out.append(rec)
        return out

    # ------------------------------------------------------------ fleet (demo data = NASA test engines)
    def fleet(self) -> dict:
        if self.fleet_cache is None:
            test, truth = self.load_test_data()
            engines = self.analyse(test, truth)
            self.fleet_cache = {"engines": engines, "test": test, "truth": truth}
        return self.fleet_cache

    def config(self) -> dict:
        return {
            "dataset": self.fd, "sensors": [{"sensor": s, "name": SENSOR_NAMES[s]} for s in self.sensors],
            "rul_cap": self.rul_cap, "window": self.window, "interval_coverage": 1 - self.alpha,
            "health_index_threshold": self.ae_thr, "policy": self.policy,
            "uncertainty_method": "MC-Dropout LSTM + conformal calibration",
            "models": (self.results.reset_index().rename(columns={"index": "model"}).round(3)
                       .astype(object).where(self.results.reset_index().notna(), None).to_dict("records")
                       if self.results is not None else []),
        }
