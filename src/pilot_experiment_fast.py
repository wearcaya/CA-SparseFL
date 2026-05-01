from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pulp
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_pilot_fast"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
N_HOURS = 720
WINDOW = 12
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
D = WINDOW * len(FEATURES)
K = 4
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 0.025

STATIONS = [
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
RED = "#B23A48"
YELLOW = "#E3B23C"


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)


def generate_station_frame(station, idx, n_hours=N_HOURS):
    rng = np.random.default_rng(SEED + idx)
    t = np.arange(n_hours)
    hour = t % 24
    day = t // 24
    base = 28 + 5.5 * idx + rng.normal(0, 2)
    volatility = 7 + (idx % 4) * 4
    episode_prob = 0.015 + 0.006 * (idx % 5)
    traffic_cycle = 10 * np.sin(2 * np.pi * (hour - 8) / 24) + 6 * np.sin(2 * np.pi * (hour - 18) / 24)
    weather_cycle = 9 * np.sin(2 * np.pi * day / 20 + idx / 3)
    pm25 = np.zeros(n_hours)
    pm25[0] = max(5, base + rng.normal(0, volatility))
    for k in range(1, n_hours):
        episode = rng.gamma(2.0, 11.0) if rng.random() < episode_prob else 0.0
        pm25[k] = 0.70 * pm25[k-1] + 0.30 * (base + traffic_cycle[k] + weather_cycle[k] + episode) + rng.normal(0, volatility)
        pm25[k] = max(2, pm25[k])
    temp = 12 + 5 * np.sin(2*np.pi*hour/24) + rng.normal(0, 2, n_hours)
    rain = (rng.random(n_hours) < 0.04).astype(float) * rng.gamma(1.2, 0.7, n_hours)
    wspm = np.maximum(0.1, rng.normal(2.0 + idx*0.04, 0.7, n_hours))
    pm10 = np.maximum(2, pm25 * rng.normal(1.45, 0.08, n_hours) + rng.normal(0, 10, n_hours))
    so2 = np.maximum(1, 0.11 * pm25 + rng.normal(5 + idx * 0.2, 3.5, n_hours))
    no2 = np.maximum(2, 0.27 * pm25 + 8 * np.maximum(0, np.sin(2*np.pi*(hour-7)/24)) + rng.normal(10, 4.5, n_hours))
    co = np.maximum(100, 16 * pm25 + rng.normal(260, 70, n_hours))
    o3 = np.maximum(1, 58 - 0.20 * pm25 + 9 * np.sin(2*np.pi*(hour-13)/24) + rng.normal(0, 7, n_hours))
    pres = 1010 + rng.normal(0, 5, n_hours)
    dewp = temp - rng.normal(6, 3, n_hours)
    return pd.DataFrame({
        "station": station, "hour": hour, "PM2.5": pm25, "PM10": pm10, "SO2": so2,
        "NO2": no2, "CO": co, "O3": o3, "TEMP": temp, "PRES": pres,
        "DEWP": dewp, "RAIN": rain, "WSPM": wspm,
    })


def build_xy(df):
    vals = df[FEATURES].values.astype(float)
    xs, ys = [], []
    for i in range(len(vals) - WINDOW):
        xs.append(vals[i:i+WINDOW].reshape(-1))
        ys.append(vals[i+WINDOW, 0])
    x = np.asarray(xs)
    y = np.asarray(ys)
    n = len(x)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    x_train, y_train = x[:n_train], y[:n_train]
    x_val, y_val = x[n_train:n_train+n_val], y[n_train:n_train+n_val]
    x_test, y_test = x[n_train+n_val:], y[n_train+n_val:]
    xm = x_train.mean(axis=0); xsdev = x_train.std(axis=0) + 1e-8
    ym = y_train.mean(); ysdev = y_train.std() + 1e-8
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
        for start in range(0, n, 128):
            batch = idx[start:start+128]
            xb, yb = x[batch], y[batch]
            err = predict(params, xb) - yb
            grad_w = xb.T @ err / len(batch)
            grad_b = float(err.mean())
            params["w"] -= LR * grad_w
            params["b"] -= LR * grad_b
    # Sparse local delta.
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
    for cid, c in clients.items():
        x, y = c["test"]
        pred = predict(params, x)
        pred_orig = pred * c["y_std"] + c["y_mean"]
        y_orig = y * c["y_std"] + c["y_mean"]
        maes.append(np.mean(np.abs(pred_orig - y_orig)))
        rmses.append(np.sqrt(np.mean((pred_orig - y_orig)**2)))
    return float(np.mean(maes)), float(np.mean(rmses))


@dataclass
class State:
    ctype: str
    battery: float
    count: int = 0


def init_states():
    states = {}
    for i, cid in enumerate(STATIONS):
        ctype = "grid" if i < 4 else "battery" if i < 8 else "solar"
        states[cid] = State(ctype, 100.0 if ctype == "grid" else 80.0 if ctype == "battery" else 70.0)
    return states


def energy(cid, clients, rho):
    base = 1.0 + len(clients[cid]["train"][0]) / 800.0
    comm = 0.8 * rho
    factor = {"grid": 0.9, "battery": 1.1, "solar": 1.0}[clients[cid]["ctype"]]
    return factor * (base + comm)


def solar_harvest(cid, rnd, clients):
    if clients[cid]["ctype"] != "solar":
        return 0.0
    hour = rnd % 24
    s = max(0, math.sin(math.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0
    return 3.5 * s * max(0.3, 1 - clients[cid]["rain_ratio"])


def select(method, clients, states, rho):
    available = [cid for cid in STATIONS if states[cid].battery >= energy(cid, clients, rho)]
    if len(available) < K:
        available = STATIONS.copy()
    if method == "random_dense" or method == "sparse_random":
        return random.sample(available, K)
    if method == "energy_only":
        return sorted(available, key=lambda c: energy(c, clients, rho))[:K]
    prob = pulp.LpProblem("ca_sparsefl", pulp.LpMaximize)
    x = {cid: pulp.LpVariable(f"x_{cid}", cat="Binary") for cid in STATIONS}
    max_std = max(clients[cid]["pm25_std"] for cid in STATIONS)
    max_mean = max(clients[cid]["pm25_mean"] for cid in STATIONS)
    prob += pulp.lpSum(x[cid] * (
        1.0 * clients[cid]["pm25_std"] / max_std +
        0.8 * clients[cid]["pm25_mean"] / max_mean -
        0.55 * energy(cid, clients, rho) -
        0.35 * states[cid].count
    ) for cid in STATIONS)
    prob += pulp.lpSum(x[cid] for cid in STATIONS) == K
    prob += pulp.lpSum(x[cid] * energy(cid, clients, rho) for cid in STATIONS) <= 18.0
    for cid in STATIONS:
        prob += x[cid] * energy(cid, clients, rho) <= states[cid].battery
    for zclients in ZONES.values():
        prob += pulp.lpSum(x[cid] for cid in zclients) >= 1
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    selected = [cid for cid in STATIONS if x[cid].value() is not None and x[cid].value() > 0.5]
    return selected if len(selected) == K else sorted(available, key=lambda c: states[c].count)[:K]


def run_method(method, rho, clients):
    seed_all()
    params = init_model()
    states = init_states()
    for cid, st in states.items(): clients[cid]["ctype"] = st.ctype
    counts = defaultdict(int)
    metrics = []
    batteries = []
    dense_bytes = (D + 1) * 8 * K
    for rnd in range(1, ROUNDS+1):
        selected = select(method, clients, states, rho)
        local, weights = [], []
        e_sum = 0
        for cid in selected:
            lp, n = local_train(params, clients[cid]["train"], rho)
            local.append(lp); weights.append(n)
            e = energy(cid, clients, rho); e_sum += e
            states[cid].count += 1; counts[cid] += 1
            if states[cid].ctype != "grid":
                states[cid].battery = min(100, max(0, states[cid].battery - e + solar_harvest(cid, rnd, clients)))
        params = aggregate(local, weights)
        mae, rmse = evaluate(params, clients)
        probs = np.array([v/sum(counts.values()) for v in counts.values() if v > 0])
        entropy = float(-(probs*np.log(probs)).sum()/np.log(len(STATIONS))) if len(probs) else 0
        metrics.append({
            "method": method, "rho": rho, "round": rnd,
            "selected_clients": ";".join(selected),
            "global_mae": mae, "global_rmse": rmse,
            "energy_used": e_sum, "bytes_uploaded": dense_bytes*rho,
            "dense_bytes": dense_bytes,
            "communication_savings_pct": 100*(1-rho),
            "participation_entropy_norm": entropy,
        })
        for cid in STATIONS:
            batteries.append({"method": method, "round": rnd, "client": cid, "battery": states[cid].battery, "client_type": states[cid].ctype})
    sel = pd.DataFrame([{"method": method, "client": cid, "selected_count": counts[cid], "client_type": states[cid].ctype} for cid in STATIONS])
    return pd.DataFrame(metrics), sel, pd.DataFrame(batteries)


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close()


def plot_data(frames):
    all_df = pd.concat(frames.values(), ignore_index=True)
    all_df.to_csv(OUT / "pilot_station_observations.csv", index=False)
    data = [frames[s]["PM2.5"].values for s in STATIONS]
    plt.figure(figsize=(10, 4.8))
    bp = plt.boxplot(data, tick_labels=STATIONS, patch_artist=True, showfliers=False)
    for patch in bp['boxes']:
        patch.set_facecolor(LIGHT_GREEN); patch.set_edgecolor(GREEN)
    plt.xticks(rotation=45, ha="right"); plt.ylabel("PM2.5")
    plt.title("Non-IID PM2.5 Distribution by Urban Monitoring Station")
    plt.grid(axis="y", alpha=0.3); savefig("dataset_pm25_boxplot_by_station")

    summary = all_df.groupby("station")["PM2.5"].agg(["mean", "std", "min", "max", "count"]).reset_index()
    summary.to_csv(OUT / "pilot_client_distribution_summary.csv", index=False)
    plt.figure(figsize=(9, 4.5))
    plt.bar(summary["station"], summary["mean"], yerr=summary["std"], color=LIGHT_BROWN, edgecolor=BROWN, capsize=3)
    plt.xticks(rotation=45, ha="right"); plt.ylabel("PM2.5 mean ± std")
    plt.title("Client Heterogeneity: Station-Level PM2.5 Statistics")
    plt.grid(axis="y", alpha=0.3); savefig("client_pm25_mean_std")

    pivot = summary[["station", "mean", "std", "max"]].set_index("station")
    plt.figure(figsize=(7, 5))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label="Value")
    plt.xticks(range(3), pivot.columns); plt.yticks(range(len(pivot)), pivot.index)
    plt.title("Heatmap of Client-Level Distribution Statistics")
    savefig("client_distribution_heatmap")


def plot_results(metrics, selection, battery):
    final = metrics.sort_values("round").groupby("method").tail(1).copy()
    final.to_csv(OUT / "pilot_final_results.csv", index=False)

    plt.figure(figsize=(8, 4.5))
    for method, sub in metrics.groupby("method"):
        plt.plot(sub["round"], sub["global_mae"], marker="o", label=method)
    plt.xlabel("Round"); plt.ylabel("MAE (PM2.5 units)")
    plt.title("Forecasting Error Across Federated Rounds")
    plt.grid(alpha=0.3); plt.legend(fontsize=8); savefig("results_mae_by_round")

    plt.figure(figsize=(8, 4.5))
    f = final.sort_values("global_mae")
    plt.bar(f["method"], f["global_mae"], color=BLUE, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right"); plt.ylabel("Final MAE")
    plt.title("Final Predictive Error by Method")
    plt.grid(axis="y", alpha=0.3); savefig("results_final_mae")

    plt.figure(figsize=(8, 4.5))
    comm = metrics.groupby("method")["communication_savings_pct"].mean().reset_index()
    plt.bar(comm["method"], comm["communication_savings_pct"], color=GREEN, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right"); plt.ylabel("Communication savings (%)")
    plt.title("Average Communication Savings Relative to Dense Updates")
    plt.grid(axis="y", alpha=0.3); savefig("results_communication_savings")

    plt.figure(figsize=(8, 4.5))
    energy = metrics.groupby("method")["energy_used"].sum().reset_index()
    plt.bar(energy["method"], energy["energy_used"], color=LIGHT_BROWN, edgecolor=BROWN)
    plt.xticks(rotation=25, ha="right"); plt.ylabel("Total estimated energy")
    plt.title("Total Estimated Energy Consumption")
    plt.grid(axis="y", alpha=0.3); savefig("results_total_energy")

    plt.figure(figsize=(8, 4.8))
    for method, sub in metrics.groupby("method"):
        plt.scatter(sub["energy_used"].cumsum(), sub["global_mae"], label=method, s=35)
    plt.xlabel("Cumulative estimated energy"); plt.ylabel("MAE")
    plt.title("Energy-Accuracy Trade-off")
    plt.grid(alpha=0.3); plt.legend(fontsize=8); savefig("results_energy_accuracy_tradeoff")

    sub = selection[selection["method"] == "ca_sparsefl"]
    plt.figure(figsize=(9, 4.5))
    colors = [GREEN if t == "solar" else BROWN if t == "battery" else BLUE for t in sub["client_type"]]
    plt.bar(sub["client"], sub["selected_count"], color=colors, edgecolor=GRAY)
    plt.xticks(rotation=45, ha="right"); plt.ylabel("Selection count")
    plt.title("CA-SparseFL Client Selection Frequency")
    plt.grid(axis="y", alpha=0.3); savefig("selection_frequency_ca_sparsefl")

    plt.figure(figsize=(8, 4.5))
    fair = metrics.groupby("method")["participation_entropy_norm"].last().reset_index()
    plt.bar(fair["method"], fair["participation_entropy_norm"], color=LIGHT_GREEN, edgecolor=GREEN)
    plt.xticks(rotation=25, ha="right"); plt.ylim(0, 1.05)
    plt.ylabel("Normalized participation entropy")
    plt.title("Participation Fairness by Method")
    plt.grid(axis="y", alpha=0.3); savefig("participation_fairness_entropy")

    subb = battery[battery["method"] == "ca_sparsefl"]
    plt.figure(figsize=(9, 4.8))
    for cid, sub in subb.groupby("client"):
        plt.plot(sub["round"], sub["battery"], linewidth=1.2, label=cid)
    plt.xlabel("Round"); plt.ylabel("Battery level")
    plt.title("Battery Trajectories under CA-SparseFL")
    plt.grid(alpha=0.3); plt.legend(ncol=3, fontsize=7); savefig("battery_trajectories_ca_sparsefl")


def main():
    seed_all()
    frames = {s: generate_station_frame(s, i) for i, s in enumerate(STATIONS)}
    plot_data(frames)
    clients = {}
    for i, s in enumerate(STATIONS):
        train, val, test, ym, ys = build_xy(frames[s])
        clients[s] = {
            "train": train, "val": val, "test": test, "y_mean": ym, "y_std": ys,
            "pm25_mean": float(frames[s]["PM2.5"].mean()),
            "pm25_std": float(frames[s]["PM2.5"].std()),
            "rain_ratio": float((frames[s]["RAIN"] > 0).mean()),
            "ctype": "grid" if i < 4 else "battery" if i < 8 else "solar",
        }

    methods = [("random_dense", 1.0), ("sparse_random", 0.5), ("energy_only", 0.5), ("ca_sparsefl", 0.5)]
    metrics, selections, batteries = [], [], []
    for method, rho in methods:
        print(f"Running {method} rho={rho}")
        m, s, b = run_method(method, rho, clients)
        metrics.append(m); selections.append(s); batteries.append(b)
    metrics = pd.concat(metrics, ignore_index=True)
    selection = pd.concat(selections, ignore_index=True)
    battery = pd.concat(batteries, ignore_index=True)
    metrics.to_csv(OUT / "pilot_round_metrics.csv", index=False)
    selection.to_csv(OUT / "pilot_selection_counts.csv", index=False)
    battery.to_csv(OUT / "pilot_battery_trajectories.csv", index=False)
    plot_results(metrics, selection, battery)
    print("Saved outputs to", OUT)
    print(pd.read_csv(OUT / "pilot_final_results.csv").to_string(index=False))

if __name__ == "__main__":
    main()
