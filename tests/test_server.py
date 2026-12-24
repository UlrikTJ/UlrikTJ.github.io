import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

import app as server
import stats_db

NOW = datetime.now(stats_db.TIMEZONE)


def point(when, cpu=10.0):
    return {
        "timestamp": when.isoformat(), "cpu_usage": cpu, "cpu_usage_per_core": [cpu, cpu],
        "memory_usage": 20.0, "disk_usage": 30.0, "cpu_temp": 40.0, "gpu_temp": None,
        "gpu_usage": None, "nvme_temp": 35.0, "uptime": 0.0,
    }


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(stats_db, "DB_FILE", str(tmp_path / "stats.db"))
    return server.create_app().test_client()


def test_empty_database(client):
    assert client.get("/data.json").json == {"latest": None, "history": []}


def test_latest_is_newest_and_history_covers_the_range(client):
    minutes = range(3 * 24 * 60, 0, -1)  # three days, one point a minute
    stats_db.save_points([point(NOW - timedelta(minutes=m), cpu=float(m % 100)) for m in minutes])
    data = client.get("/data.json?range=day").json
    assert data["latest"]["timestamp"] == (NOW - timedelta(minutes=1)).isoformat()
    assert data["latest"]["cpu_usage_per_core"] == [1.0, 1.0]
    history = [datetime.fromisoformat(p["timestamp"]) for p in data["history"]]
    assert len(history) > 450
    assert history == sorted(history)
    assert history[0] - (NOW - timedelta(days=1)) < timedelta(minutes=5)
    assert NOW - history[-1] < timedelta(minutes=5)


def test_unknown_range(client):
    assert client.get("/data.json?range=forever").status_code == 400


@pytest.mark.parametrize("change", [
    {"structure": "banana"}, {"modes": 100000}, {"modes": "100"}, {"n1": None},
    {"innerRadius": 3e-6, "outerRadius": 2e-6}, {"wavelength": float("nan")},
])
def test_bad_simulation_input(client, change):
    response = client.post("/simulate", json={"structure": "flat", "modes": 10, **change})
    assert response.status_code == 400
    assert response.json["error"]


def test_simulate(client):
    # The page's slider maximum, which rounds to just above 20e-6 in floating point.
    response = client.post("/simulate", json={"structure": "flat", "modes": 10, "outerRadius": 20 * 1e-6})
    assert response.status_code == 200
    assert set(response.json) == {"efficiency", "heatmap"}


def test_simulator_busy(client):
    server.simulation_slots.acquire()
    server.simulation_slots.acquire()
    try:
        assert client.post("/simulate", json={"modes": 10}).status_code == 503
    finally:
        server.simulation_slots.release()
        server.simulation_slots.release()


def test_mathcad(client, monkeypatch):
    monkeypatch.setattr(server, "convert_mathcad_to_latex", lambda expression: "x")
    assert client.post("/mathcad_to_latex", json={"expression": "(+ a b)"}).json == {"latex": "x"}
    assert client.post("/mathcad_to_latex", json={"expression": ""}).status_code == 400
    assert client.post("/mathcad_to_latex", data="nope").status_code == 400


def test_cors(client):
    allowed = client.get("/", headers={"Origin": "https://ulriktj.github.io"})
    assert allowed.headers["Access-Control-Allow-Origin"] == "https://ulriktj.github.io"
    assert "Access-Control-Allow-Origin" not in client.get("/", headers={"Origin": "https://evil.example"}).headers
