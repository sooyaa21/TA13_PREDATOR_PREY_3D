
from flask import Flask, jsonify, render_template, request
import pandas as pd
import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Dataset_Hudson_Bay_Hare_Lynx.csv"

DEFAULT_PARAMS = {
    "alpha": 0.937847264235763,
    "beta": 0.04738760577025129,
    "delta": 0.016309872068424595,
    "gamma": 0.4390688218053664
}


def load_dataset():
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    required = ["Year", "Hare", "Lynx"]
    if not all(col in df.columns for col in required):
        raise ValueError("Dataset harus memiliki kolom Year, Hare, dan Lynx.")

    df = df[required].dropna().sort_values("Year")

    return df


def lotka_volterra(t, state, alpha, beta, delta, gamma):
    hare, lynx = state

    dhare = alpha * hare - beta * hare * lynx
    dlynx = delta * hare * lynx - gamma * lynx

    return [dhare, dlynx]


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))

    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)

    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2
    }


def run_simulation(params):
    df = load_dataset()

    years = df["Year"].to_numpy(dtype=float)
    hare_actual = df["Hare"].to_numpy(dtype=float)
    lynx_actual = df["Lynx"].to_numpy(dtype=float)

    alpha = float(params["alpha"])
    beta = float(params["beta"])
    delta = float(params["delta"])
    gamma = float(params["gamma"])

    values = [alpha, beta, delta, gamma]

    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError("Semua parameter harus berupa angka positif.")

    initial_state = [hare_actual[0], lynx_actual[0]]

    solution = solve_ivp(
        lotka_volterra,
        (years[0], years[-1]),
        initial_state,
        t_eval=years,
        args=(alpha, beta, delta, gamma),
        method="LSODA",
        rtol=1e-7,
        atol=1e-9
    )

    if not solution.success:
        raise ValueError("Integrasi model gagal.")

    hare_simulated = solution.y[0]
    lynx_simulated = solution.y[1]

    return {
        "years": years.tolist(),
        "hare_actual": hare_actual.tolist(),
        "lynx_actual": lynx_actual.tolist(),
        "hare_simulated": hare_simulated.tolist(),
        "lynx_simulated": lynx_simulated.tolist(),
        "metrics": {
            "hare_rmse": calculate_metrics(
                hare_actual, hare_simulated
            )["rmse"],
            "hare_mae": calculate_metrics(
                hare_actual, hare_simulated
            )["mae"],
            "hare_r2": calculate_metrics(
                hare_actual, hare_simulated
            )["r2"],
            "lynx_rmse": calculate_metrics(
                lynx_actual, lynx_simulated
            )["rmse"],
            "lynx_mae": calculate_metrics(
                lynx_actual, lynx_simulated
            )["mae"],
            "lynx_r2": calculate_metrics(
                lynx_actual, lynx_simulated
            )["r2"]
        },
        "parameters": params
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    try:
        return jsonify(run_simulation(DEFAULT_PARAMS))
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    try:
        params = request.get_json(silent=True) or {}
        return jsonify(run_simulation(params))
    except Exception as error:
        return jsonify({"error": str(error)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
