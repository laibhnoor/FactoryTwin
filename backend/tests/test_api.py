import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.ml import DATA_DIR, COLS


def client():
    return TestClient(app)


def test_health_and_fleet():
    with client() as c:
        assert c.get("/api/health").json()["status"] == "ok"
        f = c.get("/api/fleet").json()
        assert len(f["engines"]) == 100
        assert sum(f["counts"].values()) == 100
        e = f["engines"][0]
        assert e["rul_lower"] <= e["rul_pred"] <= e["rul_upper"]


def test_engine_detail():
    with client() as c:
        d = c.get("/api/engines/34").json()
        assert len(d["history"]["cycle"]) == len(d["history"]["health_index"]) == len(d["history"]["rul_pred"])
        assert c.get("/api/engines/9999").status_code == 404


def test_predict_matches_fleet():
    test = pd.read_csv(DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=COLS)
    rows = test[test.unit == 34].drop(columns="unit").to_dict("records")
    with client() as c:
        p = c.post("/api/predict", json={"engine_id": 34, "readings": rows}).json()
        fleet = {e["engine_id"]: e for e in c.get("/api/fleet").json()["engines"]}
        assert abs(p["rul_pred"] - fleet[34]["rul_pred"]) < 0.5
        # short history (fewer cycles than the LSTM window) must still work
        short = c.post("/api/predict", json={"readings": rows[:5]})
        assert short.status_code == 200


def test_config():
    with client() as c:
        r = c.get("/api/config")
        assert r.status_code == 200
        assert len(r.json()["sensors"]) == 14
