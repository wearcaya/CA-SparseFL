from __future__ import annotations

"""
Fast real-data experiment for CA-SparseFL.

This script reads the real Beijing Multi-Site Air Quality CSV files and runs the
same lightweight FL-style experiment used in the paper figures:

- Random-Dense
- Sparse-Random
- Energy-Only
- CA-SparseFL

It does not require Flower. It is intended for fast final-result generation on
the real UCI dataset. The Flower/PyTorch code is still included separately as a
more complete implementation path.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pulp
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "dataset"
OUT = ROOT / "outputs_real_fast"
FIG = OUT / "figures"
PAPER_FIG = ROOT.parent / "paper" / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
PAPER_FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_ROWS_PER_STATION = None  # Use None for all rows; set e.g. 6000 for a quick test.
WINDOW = 12
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
D = WINDOW * len(FEATURES)
K = 4
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 0.025

STATIONS_ORDER = [
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"
]
ZONES = {
    "north": ["Aotizhongxin", "Changping", "Dingling", "Huairou"],
    "central": ["Dongsi", "Guanyuan", "Nongzhanguan", "Tiantan"],
    "south_west": ["Gucheng", "Shunyi", "Wanliu", "Wanshouxigong"],
}

GREEN = "#2E8B57"
LIGHT_GREEN = "#8FBC8F"
BROWN = "#8B5A2B"
LIGHT_BROWN = "#C8A165"
BLUE = "#3C78D8"
GRAY = "#666666"


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def find_csv_files() -> List[Path]:
    files = sorted(DATASET_ROOT.rglob("*.csv"))
    files = [f for f in files if "PRSA" in f.name or "20130301" in f.name]
    if not files:
        raise FileNotFoundError(
            f"No Beijing CSV files found under {DATASET_ROOT}.\n"
            "Expected files like PRSA_Data_Aotizhongxin_20130301-20170228.csv.\n"
            "Download and extract the UCI zip into code/dataset/."
        )
    return files


def load_real_station_frames() -> Dict[str, pd.DataFrame]:
    frames: Dict[str, pd.DataFrame] = {}
    for fp in find_csv_files():
        df = pd.read_csv(fp)
        if "station" in df.columns:
            station = str(df["station"].dropna().iloc[0])
        else:
            # Fall back to filename parsing.
            station = fp.stem.replace("PRSA_Data_", "").replace("_20130301-20170228", "")
            df["station"] = station
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {fp.name}: {missing}")
        if MAX_ROWS_PER_STATION is not None:
            df = df.head(MAX_ROWS_PER_STATION).copy()
        # Clean and impute per station.
        df = df[["station"] + FEATURES].copy()
        df[FEATURES] = df[FEATURES].replace("NA", np.nan).astype(float)
        df[FEATURES] = df[FEATURES].interpolate(method="linear", limit_direction="both")
        df[FEATURES] = df[FEATURES].ffill().bfill()
        frames[station] = df.reset_index(drop=True)
    # Use stable order where possible.
    ordered = {s: frames[s] for s in STATIONS_ORDER if s in frames}
    for s, df in frames.items():
        if s not in ordered:
            ordered[s] = df
    if len(ordered) < 2:
        raise ValueError("At least two station CSV files are required.")
    return ordered


def build_xy(df: pd.DataFrame) -> Tuple[tuple, tuple, tuple, float, float]:
    vals = df[FEATURES].values.astype(float)
    xs, ys = [], []
    for i in range(len(vals) - WINDOW):
        xs.append(vals[i:i + WINDOW].reshape(-1))
        ys.append(vals[i + WINDOW, 0])
    x = np.asarray(xs)
    y = np.asarray(ys)
    n = len(x)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    x_train, y_train = x[:n_train], y[:n_train]
    x_val, y_val = x[n_train:n_train + n_val], y[n_train:n_train + n_val]
    x_test, y_test = x[n_train + n_val:], y[n_train + n_val:]
    xm = x_train.mean(axis=0)
    xsdev = x_train.std(axis=0) + 1e-8
    ym = float(y_train.mean())
    ysdev = float(y_train.std() + 1e-8)

    def sx(a): return (a - xm) / xsdev
    def sy(a): return (a - ym) / ysdev

    return (sx(x_train), sy(y_train)), (sx(x_val), sy(y_val)), (sx(x_test), sy(y_test)), ym, ysdev


def init_model():
    rng = np.random.default_rng(SEED)
    return {"w": rng.normal(0, 0.01, D), "b": 0.0}


def predict(params, x):
    return x @ params["w"] + params["b"]


def local_train(global_params, train, rho):
    x, y = train
    params = {"w": global_params["w"].copy(), "b": float(global_params["b"])}
    n = len(x)
    for _ in range(LOCAL_EPOCHS):
        idx = np.random.permutation(n)
        for start in range(0, n, 256):
            batch = idx[start:start + 256]
            xb, yb = x[batch], y[batch]
            err = predict(params, xb) - yb
            grad_w = xb.T @ err / len(batch)
            grad_b = float(err.mean())
            params["w"] -= LR * grad_w
            params["b"] -= LR * grad_b
    dw = params["w"] - global_params["w"]
    if rho < 1.0:
        k = max(1, int(len(dw) * rho))
        keep = np.argpartition(np.abs(dw), -k)[-k:]
        mask = np.zeros_like(dw)
        mask[keep] = 1
        dw = dw * mask
    return {"w": global_params["w"] + dw, "b": params["b"]}, n


def aggregate(local_params, weights):
    total = sum(weights)
    w = sum(p["w"] * wt for p, wt in zip(local_params, weights)) / total
    b = sum(p["b"] * wt for p, wt in zip(local_params, weights)) / total
    return {"w": w, "b": float(b)}


def evaluate(params, clients):
    maes, rmses = [], []
    for _, c in clients.items():
        x, y = c["test"]
        pred = predict(params, x)
        pred_orig = pred * c["y_std"] + c["y_mean"]
        y_orig = y * c["y_std"] + c["y_mean"]
        maes.append(np.mean(np.abs(pred_orig - y_orig)))
        rmses.append(np.sqrt(np.mean((pred_orig - y_orig) ** 2)))
    return float(np.mean(maes)), float(np.mean(rmses))


@dataclass
class State:
    ctype: str
    battery: float
    count: int = 0


def init_states(stations: List[str]):
    states = {}
    for i, cid in enumerate(stations):
        ctype = "grid" if i < 4 else "battery" if i < 8 else "solar"
        states[cid] = State(ctype, 100.0 if ctype == "grid" else 80.0 if ctype == "battery" else 70.0)
    return states


def energy(cid, clients, rho):
    base = 1.0 + len(clients[cid]["train"][0]) / 8000.0
    comm = 0.8 * rho
    factor = {"grid": 0.9, "battery": 1.1, "solar": 1.0}[clients[cid]["ctype"]]
    return factor * (base + comm)


def solar_harvest(cid, rnd, clients):
    if clients[cid]["ctype"] != "solar":
        return 0.0
    hour = rnd % 24
    s = max(0, math.sin(math.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0
    return 3.5 * s * max(0.3, 1 - clients[cid]["rain_ratio"])


def select(method, stations, zones, clients, states, rho):
    available = [cid for cid in stations if states[cid].battery >= energy(cid, clients, rho)]
    if len(available) < min(K, len(stations)):
        available = stations.copy()
    if method in {"random_dense", "sparse_random"}:
        return random.sample(available, min(K, len(available)))
    if method == "energy_only":
        return sorted(available, key=lambda c: energy(c, clients, rho))[:K]

    prob = pulp.LpProblem("ca_sparsefl", pulp.LpMaximize)
    x = {cid: pulp.LpVariable(f"x_{cid}", cat="Binary") for cid in stations}
    max_std = max(clients[cid]["pm25_std"] for cid in stations)
    max_mean = max(clients[cid]["pm25_mean"] for cid in stations)
    prob += pulp.lpSum(x[cid] * (
        1.0 * clients[cid]["pm25_std"] / max_std +
        0.8 * clients[cid]["pm25_mean"] / max_mean -
        0.55 * energy(cid, clients, rho) -
        0.35 * states[cid].count
    ) for cid in stations)
    prob += pulp.lpSum(x[cid] for cid in stations) == min(K, len(stations))
    prob += pulp.lpSum(x[cid] * energy(cid, clients, rho) for cid in stations) <= 18.0
    for cid in stations:
        prob += x[cid] * energy(cid, clients, rho) <= states[cid].battery
    for zclients in zones.values():
        valid = [cid for cid in zclients if cid in stations]
        if valid and len(valid) <= min(K, len(stations)):
            prob += pulp.lpSum(x[cid] for cid in valid) >= 1
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    selected = [cid for cid in stations if x[cid].value() is not None and x[cid].value() > 0.5]
    return selected if len(selected) == min(K, len(stations)) else sorted(available, key=lambda c: states[c].count)[:K]


def participation_entropy(counts, stations):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([counts[c] / total for c in stations if counts[c] > 0])
    return float(-(probs * np.log(probs)).sum() / np.log(len(stations)))


def run_method(method, rho, stations, zones, clients):
    seed_all()
    params = init_model()
    states = init_states(stations)
    for cid, st in states.items():
        clients[cid]["ctype"] = st.ctype
    counts = defaultdict(int)
    metrics, batteries = [], []
    dense_bytes = (D + 1) * 8 * min(K, len(stations))
    for rnd in range(1, ROUNDS + 1):
        selected = select(method, stations, zones, clients, states, rho)
        local, weights = [], []
        e_sum = 0.0
        for cid in selected:
            lp, n = local_train(params, clients[cid]["train"], rho)
            local.append(lp)
            weights.append(n)
            e = energy(cid, clients, rho)
            e_sum += e
            states[cid].count += 1
            counts[cid] += 1
            if states[cid].ctype != "grid":
                states[cid].battery = min(100, max(0, states[cid].battery - e + solar_harvest(cid, rnd, clients)))
        params = aggregate(local, weights)
        mae, rmse = evaluate(params, clients)
        metrics.append({
            "method": method,
            "rho": rho,
            "round": rnd,
            "selected_clients": ";".join(selected),
            "global_mae": mae,
            "global_rmse": rmse,
            "energy_used": e_sum,
            "bytes_uploaded": dense_bytes * rho,
            "dense_bytes": dense_bytes,
            "communication_savings_pct": 100 * (1 - rho),
            "participation_entropy_norm": participation_entropy(counts, stations),
        })
        for cid in stations:
            batteries.append({
                "method": method,
                "round": rnd,
                "client": cid,
                "battery": states[cid].battery,
                "client_type": states[cid].ctype,
            })
    selection = pd.DataFrame([
        {"method": method, "client": cid, "selected_count": counts[cid], "client_type": states[cid].ctype}
        for cid in stations
    ])
    return pd.DataFrame(metrics), selection, pd.DataFrame(batteries)


def savefig(name):
    plt.tight_layout()
    for target in [FIG, PAPER_FIG]:
        plt.savefig(target / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.savefig(target / f"{name}.pdf", bbox_inches="tight")
    plt.close()


def plot_data(frames):
    all_df = pd.concat(frames.values(), ignore_index=True)
    all_df.to_csv(OUT / "real_station_observations.csv", index=False)
    stations = list(frames.keys())
    data = [frames[s]["PM2.5"].values for s in stations]
    plt.figure(figsize=(10, 4.8))
    bp = plt.boxplot(data, tick_labels=stations, patch_artist=True, showfliers=False)
    for patch in bp['boxes']:
        patch.set_facecolor(LIGHT_GREEN)
        patch.set_edgecolor(GREEN)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("PM2.5")
    plt.title("Real Non-IID PM2.5 Distribution by Beijing Monitoring Station")
    plt.grid(axis="y", alpha=0.3)
    savefig("dataset_pm25_boxplot_by_station")

    summary = all_df.groupby("station")["PM2.5"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    summary.to_csv(OUT / "real_client_distribution_summary.csv", index=False)
    plt.figure(figsize=(9, 4.5))
    plt.bar(summary["station"], summary["mean"], yerr=summary["std"], color=LIGHT_BROWN, edgecolor=BROWN, capsize=3)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("PM2.5 mean ± std")
    plt.title("Real Client Heterogeneity: Station-Level PM2.5 Statistics")
    plt.grid(axis="y", alpha=0.3)
    savefig("client_pm25_mean_std")


def plot_results(metrics, selection, battery):
    final = metrics.sort_values("round").groupby("method").tail(1).copy()
    final.to_csv(OUT / "real_final_results.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    for method, sub in metrics.groupby("method"):
        plt.plot(sub["round"], sub["global_mae"], marker="o", label=method)
    plt.xlabel("Round")
    plt.ylabel("MAE (PM2.5 units)")
    plt.title("Forecasting Error Across Federated Rounds")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    savefig("results_mae_by_round")

    plt.figure(figsize=(8, 4.5))
    f = final.sort_values("global_mae")
    plt.bar(f["method"], f["global_mae"], color=BLUE, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Final MAE")
    plt.title("Final Predictive Error by Method")
    plt.grid(axis="y", alpha=0.3)
    savefig("results_final_mae")

    plt.figure(figsize=(8, 4.5))
    comm = metrics.groupby("method")["communication_savings_pct"].mean().reset_index()
    plt.bar(comm["method"], comm["communication_savings_pct"], color=GREEN, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Communication savings (%)")
    plt.title("Average Communication Savings Relative to Dense Updates")
    plt.grid(axis="y", alpha=0.3)
    savefig("results_communication_savings")

    plt.figure(figsize=(8, 4.5))
    energy_df = metrics.groupby("method")["energy_used"].sum().reset_index()
    plt.bar(energy_df["method"], energy_df["energy_used"], color=LIGHT_BROWN, edgecolor=BROWN)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Total estimated energy")
    plt.title("Total Estimated Energy Consumption")
    plt.grid(axis="y", alpha=0.3)
    savefig("results_total_energy")

    sub = selection[selection["method"] == "ca_sparsefl"]
    plt.figure(figsize=(9, 4.5))
    colors = [GREEN if t == "solar" else BROWN if t == "battery" else BLUE for t in sub["client_type"]]
    plt.bar(sub["client"], sub["selected_count"], color=colors, edgecolor=GRAY)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Selection count")
    plt.title("CA-SparseFL Client Selection Frequency")
    plt.grid(axis="y", alpha=0.3)
    savefig("selection_frequency_ca_sparsefl")

    plt.figure(figsize=(8, 4.5))
    fair = metrics.groupby("method")["participation_entropy_norm"].last().reset_index()
    plt.bar(fair["method"], fair["participation_entropy_norm"], color=LIGHT_GREEN, edgecolor=GREEN)
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Normalized participation entropy")
    plt.title("Participation Fairness by Method")
    plt.grid(axis="y", alpha=0.3)
    savefig("participation_fairness_entropy")

    subb = battery[battery["method"] == "ca_sparsefl"]
    plt.figure(figsize=(9, 4.8))
    for cid, subx in subb.groupby("client"):
        plt.plot(subx["round"], subx["battery"], linewidth=1.2, label=cid)
    plt.xlabel("Round")
    plt.ylabel("Battery level")
    plt.title("Battery Trajectories under CA-SparseFL")
    plt.grid(alpha=0.3)
    plt.legend(ncol=3, fontsize=7)
    savefig("battery_trajectories_ca_sparsefl")


def main():
    seed_all()
    frames = load_real_station_frames()
    stations = list(frames.keys())
    zones = {k: [c for c in v if c in stations] for k, v in ZONES.items()}
    plot_data(frames)

    clients = {}
    for i, station in enumerate(stations):
        train, val, test, ym, ys = build_xy(frames[station])
        ctype = "grid" if i < 4 else "battery" if i < 8 else "solar"
        clients[station] = {
            "train": train,
            "val": val,
            "test": test,
            "y_mean": ym,
            "y_std": ys,
            "pm25_mean": float(frames[station]["PM2.5"].mean()),
            "pm25_std": float(frames[station]["PM2.5"].std()),
            "rain_ratio": float((frames[station]["RAIN"] > 0).mean()),
            "ctype": ctype,
        }

    methods = [("random_dense", 1.0), ("sparse_random", 0.5), ("energy_only", 0.5), ("ca_sparsefl", 0.5)]
    metrics, selections, batteries = [], [], []
    for method, rho in methods:
        print(f"Running {method} rho={rho}")
        m, s, b = run_method(method, rho, stations, zones, clients)
        metrics.append(m)
        selections.append(s)
        batteries.append(b)

    metrics_df = pd.concat(metrics, ignore_index=True)
    selection_df = pd.concat(selections, ignore_index=True)
    battery_df = pd.concat(batteries, ignore_index=True)
    metrics_df.to_csv(OUT / "real_round_metrics.csv", index=False)
    selection_df.to_csv(OUT / "real_selection_counts.csv", index=False)
    battery_df.to_csv(OUT / "real_battery_trajectories.csv", index=False)
    plot_results(metrics_df, selection_df, battery_df)

    final = pd.read_csv(OUT / "real_final_results.csv")
    print("\nSaved outputs to", OUT)
    print("Saved paper figures to", PAPER_FIG)
    print("\nFinal real-data results:")
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
