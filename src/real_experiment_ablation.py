from __future__ import annotations

"""
Expanded real-data experiment for CA-SparseFL.

This runner uses the real Beijing Multi-Site Air Quality CSV files. It keeps a
continuous prefix of MAX_ROWS_PER_STATION hourly records per station to provide a
fast, reproducible paper-scale experiment while preserving natural station-level
non-IID heterogeneity.

The selection problem is solved exactly by enumerating all K-client combinations.
For N=12 and K=4, this is only C(12,4)=495 combinations and is equivalent to
solving the small binary ILP used in the paper.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "dataset"
OUT = ROOT / "outputs_real_ablation"
FIG = OUT / "figures"
PAPER_FIG = ROOT.parent / "paper" / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
PAPER_FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_ROWS_PER_STATION = 6000
WINDOW = 12
FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
D = WINDOW * len(FEATURES)
K = 4
ROUNDS = 25
LOCAL_EPOCHS = 2
LR = 0.025
BATCH = 256
ENERGY_BUDGET = 18.0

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
LIGHT_BLUE = "#9FC5E8"
GRAY = "#666666"
ORANGE = "#E69138"
RED = "#C0504D"


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def find_csv_files() -> List[Path]:
    files = sorted(DATASET_ROOT.rglob("*.csv"))
    files = [f for f in files if "PRSA_Data_" in f.name and "20130301" in f.name]
    if not files:
        raise FileNotFoundError(f"No PRSA Beijing station CSV files found under {DATASET_ROOT}")
    return files


def load_station_frames() -> Dict[str, pd.DataFrame]:
    frames: Dict[str, pd.DataFrame] = {}
    for fp in find_csv_files():
        df = pd.read_csv(fp)
        station = str(df["station"].dropna().iloc[0]) if "station" in df.columns else fp.stem.replace("PRSA_Data_", "").replace("_20130301-20170228", "")
        if MAX_ROWS_PER_STATION is not None:
            df = df.head(MAX_ROWS_PER_STATION).copy()
        df = df[["year", "month", "day", "hour", "station"] + FEATURES].copy()
        df[FEATURES] = df[FEATURES].replace("NA", np.nan).astype(float)
        df[FEATURES] = df[FEATURES].interpolate(method="linear", limit_direction="both").ffill().bfill()
        frames[station] = df.reset_index(drop=True)
    ordered = {s: frames[s] for s in STATIONS_ORDER if s in frames}
    return ordered


def build_xy(df: pd.DataFrame) -> Tuple[tuple, tuple, tuple, float, float]:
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
        for start in range(0, n, BATCH):
            batch = idx[start:start+BATCH]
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
        mask[keep] = 1.0
        dw = dw * mask
    return {"w": global_params["w"] + dw, "b": params["b"]}, n


def aggregate(local_params, weights):
    total = sum(weights)
    return {
        "w": sum(p["w"] * wt for p, wt in zip(local_params, weights)) / total,
        "b": float(sum(p["b"] * wt for p, wt in zip(local_params, weights)) / total),
    }


def evaluate(params, clients):
    maes, rmses = [], []
    for c in clients.values():
        x, y = c["test"]
        pred = predict(params, x) * c["y_std"] + c["y_mean"]
        y_orig = y * c["y_std"] + c["y_mean"]
        maes.append(np.mean(np.abs(pred - y_orig)))
        rmses.append(np.sqrt(np.mean((pred - y_orig) ** 2)))
    return float(np.mean(maes)), float(np.mean(rmses))


@dataclass
class State:
    ctype: str
    battery: float
    count: int = 0


def init_states(stations):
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
    solar = max(0, math.sin(math.pi * (hour - 6) / 12)) if 6 <= hour <= 18 else 0.0
    return 3.5 * solar * max(0.3, 1.0 - clients[cid]["rain_ratio"])


def participation_entropy(counts, stations):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    probs = np.array([counts[c] / total for c in stations if counts[c] > 0])
    return float(-(probs * np.log(probs)).sum() / np.log(len(stations)))


def score_client(cid, clients, states, rho, weights):
    max_std = weights["max_std"]
    max_mean = weights["max_mean"]
    return (
        weights.get("alpha_q", 1.0) * clients[cid]["pm25_std"] / max_std +
        weights.get("beta_u", 0.8) * clients[cid]["pm25_mean"] / max_mean -
        weights.get("gamma_e", 0.55) * energy(cid, clients, rho) -
        weights.get("delta_h", 0.35) * states[cid].count
    )


def exact_select(stations, zones, clients, states, rho, use_zones=True, weights=None):
    if weights is None:
        weights = {}
    weights = dict(weights)
    weights["max_std"] = max(clients[c]["pm25_std"] for c in stations)
    weights["max_mean"] = max(clients[c]["pm25_mean"] for c in stations)
    available = [c for c in stations if states[c].battery >= energy(c, clients, rho)]
    if len(available) < K:
        available = stations.copy()
    best_combo, best_score = None, -1e18
    for combo in combinations(available, K):
        total_e = sum(energy(c, clients, rho) for c in combo)
        if total_e > ENERGY_BUDGET:
            continue
        if use_zones:
            ok = True
            for zclients in zones.values():
                valid = [c for c in zclients if c in stations]
                if valid and not any(c in combo for c in valid):
                    ok = False
                    break
            if not ok:
                continue
        sc = sum(score_client(c, clients, states, rho, weights) for c in combo)
        if sc > best_score:
            best_score, best_combo = sc, combo
    if best_combo is None:
        return sorted(available, key=lambda c: states[c].count)[:K]
    return list(best_combo)


def select(method, stations, zones, clients, states, rho):
    available = [c for c in stations if states[c].battery >= energy(c, clients, rho)]
    if len(available) < K:
        available = stations.copy()
    if method == "random_dense" or method == "sparse_random":
        return random.sample(available, K)
    if method == "energy_only":
        return sorted(available, key=lambda c: energy(c, clients, rho))[:K]
    if method == "ca_no_fairness":
        return exact_select(stations, zones, clients, states, rho, use_zones=True, weights={"delta_h": 0.0})
    if method == "ca_no_zones":
        return exact_select(stations, zones, clients, states, rho, use_zones=False, weights={"delta_h": 0.35})
    if method == "ca_no_context":
        return exact_select(stations, zones, clients, states, rho, use_zones=True, weights={"alpha_q": 0.0, "beta_u": 0.0, "delta_h": 0.35})
    # ca_sparsefl and rho sensitivity variants
    return exact_select(stations, zones, clients, states, rho, use_zones=True, weights={"delta_h": 0.35})


def run_method(method, rho, stations, zones, clients):
    seed_all()
    params = init_model()
    states = init_states(stations)
    for cid, st in states.items():
        clients[cid]["ctype"] = st.ctype
    counts = defaultdict(int)
    metrics, batteries = [], []
    dense_bytes = (D + 1) * 8 * K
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
                states[cid].battery = min(100.0, max(0.0, states[cid].battery - e + solar_harvest(cid, rnd, clients)))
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
            "communication_savings_pct": 100.0 * (1.0 - rho),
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
        {"method": method, "rho": rho, "client": cid, "selected_count": counts[cid], "client_type": states[cid].ctype}
        for cid in stations
    ])
    return pd.DataFrame(metrics), selection, pd.DataFrame(batteries)


def savefig(name):
    plt.tight_layout()
    for target in [FIG, PAPER_FIG]:
        plt.savefig(target / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.savefig(target / f"{name}.pdf", bbox_inches="tight")
    plt.close()


def method_label(name):
    return {
        "random_dense": "Random-Dense",
        "sparse_random": "Sparse-Random",
        "energy_only": "Energy-Only",
        "ca_sparsefl": "CA-SparseFL",
        "ca_no_fairness": "w/o Fairness",
        "ca_no_zones": "w/o Zones",
        "ca_no_context": "w/o Context",
    }.get(name, name)


def plot_data(frames):
    all_df = pd.concat(frames.values(), ignore_index=True)
    all_df.to_csv(OUT / "real_station_observations_used.csv", index=False)
    stations = list(frames.keys())
    data = [frames[s]["PM2.5"].values for s in stations]
    plt.figure(figsize=(10, 4.8))
    bp = plt.boxplot(data, tick_labels=stations, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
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
    plt.ylabel("PM2.5 mean +/- std")
    plt.title("Real Client Heterogeneity: Station-Level PM2.5 Statistics")
    plt.grid(axis="y", alpha=0.3)
    savefig("client_pm25_mean_std")
    return summary


def plot_results(metrics, selection, battery):
    metrics = metrics.copy()
    metrics["label"] = metrics["method"].map(method_label)
    final = metrics.sort_values("round").groupby(["method", "rho"]).tail(1).copy()
    final.to_csv(OUT / "real_final_results.csv", index=False)

    main_methods = ["random_dense", "sparse_random", "energy_only", "ca_sparsefl"]
    main_metrics = metrics[metrics["method"].isin(main_methods)]
    main_final = final[final["method"].isin(main_methods)]

    plt.figure(figsize=(8, 4.5))
    for method, sub in main_metrics.groupby("method"):
        plt.plot(sub["round"], sub["global_mae"], marker="o", label=method_label(method))
    plt.xlabel("Round")
    plt.ylabel("MAE (PM2.5 units)")
    plt.title("Forecasting Error Across Federated Rounds")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    savefig("results_mae_by_round")

    plt.figure(figsize=(8, 4.5))
    order = main_final.sort_values("global_mae")
    plt.bar(order["label"], order["global_mae"], color=BLUE, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Final MAE")
    plt.title("Final Predictive Error by Method")
    plt.grid(axis="y", alpha=0.3)
    savefig("results_final_mae")

    plt.figure(figsize=(8, 4.5))
    comm = main_metrics.groupby("label")["communication_savings_pct"].mean().reset_index()
    plt.bar(comm["label"], comm["communication_savings_pct"], color=GREEN, edgecolor=GRAY)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Communication savings (%)")
    plt.title("Average Communication Savings Relative to Dense Updates")
    plt.grid(axis="y", alpha=0.3)
    savefig("results_communication_savings")

    plt.figure(figsize=(8, 4.5))
    energy_df = main_metrics.groupby("label")["energy_used"].sum().reset_index()
    plt.bar(energy_df["label"], energy_df["energy_used"], color=LIGHT_BROWN, edgecolor=BROWN)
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
    fair = main_metrics.groupby("label")["participation_entropy_norm"].last().reset_index()
    plt.bar(fair["label"], fair["participation_entropy_norm"], color=LIGHT_GREEN, edgecolor=GREEN)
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

    # Ablation figure
    ablation_methods = ["ca_sparsefl", "ca_no_fairness", "ca_no_zones", "ca_no_context"]
    ab = final[(final["method"].isin(ablation_methods)) & (abs(final["rho"] - 0.5) < 1e-9)].copy()
    ab["label"] = ab["method"].map(method_label)
    ab.to_csv(OUT / "real_ablation_results.csv", index=False)
    x = np.arange(len(ab))
    width = 0.28
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.bar(x - width/2, ab["global_mae"], width, label="MAE", color=LIGHT_BLUE, edgecolor=BLUE)
    ax1.set_ylabel("Final MAE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ab["label"], rotation=25, ha="right")
    ax1.grid(axis="y", alpha=0.3)
    ax2 = ax1.twinx()
    ax2.bar(x + width/2, ab["participation_entropy_norm"], width, label="Fairness", color=LIGHT_GREEN, edgecolor=GREEN)
    ax2.set_ylabel("Participation fairness")
    ax2.set_ylim(0, 1.05)
    ax1.set_title("Ablation Analysis of CA-SparseFL Components")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2, fontsize=8)
    savefig("ablation_components")

    # Sparsity sensitivity figure
    sensitivity = final[final["method"] == "ca_sparsefl"].copy().sort_values("rho")
    sensitivity.to_csv(OUT / "real_sparsity_sensitivity.csv", index=False)
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(sensitivity["rho"], sensitivity["global_mae"], marker="o", color=BLUE, label="MAE")
    ax1.set_xlabel("Retained update fraction rho")
    ax1.set_ylabel("Final MAE")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(sensitivity["rho"], sensitivity["communication_savings_pct"], marker="s", color=GREEN, label="Comm. savings")
    ax2.set_ylabel("Communication savings (%)")
    ax1.set_title("Sparsity Sensitivity under CA-SparseFL")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
    savefig("ablation_sparsity_sensitivity")

    # Pareto/tradeoff scatter
    plt.figure(figsize=(8, 4.5))
    for _, row in main_final.iterrows():
        plt.scatter(row["energy_used"], row["global_mae"], s=100, label=row["label"])
        plt.text(row["energy_used"], row["global_mae"], "  " + row["label"], fontsize=8)
    plt.xlabel("Final-round estimated energy")
    plt.ylabel("Final MAE")
    plt.title("Energy-Accuracy Trade-off in the Final Round")
    plt.grid(alpha=0.3)
    savefig("tradeoff_energy_accuracy")

    final_summary = final[["method", "rho", "round", "global_mae", "global_rmse", "energy_used", "communication_savings_pct", "participation_entropy_norm"]].copy()
    final_summary.to_csv(OUT / "real_summary_results.csv", index=False)


def main():
    seed_all()
    frames = load_station_frames()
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

    methods = [
        ("random_dense", 1.0),
        ("sparse_random", 0.5),
        ("energy_only", 0.5),
        ("ca_sparsefl", 0.5),
        ("ca_no_fairness", 0.5),
        ("ca_no_zones", 0.5),
        ("ca_no_context", 0.5),
        ("ca_sparsefl", 1.0),
        ("ca_sparsefl", 0.75),
        ("ca_sparsefl", 0.25),
    ]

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
    print("Saved outputs to", OUT)
    print(pd.read_csv(OUT / "real_summary_results.csv").to_string(index=False))


if __name__ == "__main__":
    main()
