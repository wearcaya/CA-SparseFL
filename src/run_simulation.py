from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from client import AirQualityClient
from config import LOCAL_EPOCHS, NUM_ROUNDS, OUTPUT_DIR, FIG_DIR, RANDOM_SEED, SPARSITY_RATIO
from data.beijing_loader import FEATURES, build_federated_clients, summarize_clients
from optimization.energy_model import estimate_round_energy, init_energy_states, update_battery
from optimization.ilp_selector import solve_client_selection
from utils.metrics import participation_entropy
from utils.plotting import plot_battery_trajectories, plot_main_metrics, plot_selection_frequency


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def assign_zones(client_ids: List[str]) -> Dict[str, List[str]]:
    sorted_ids = sorted(client_ids)
    return {
        "north": sorted_ids[:4],
        "central": sorted_ids[4:8],
        "south": sorted_ids[8:12],
    }


def average_parameters(params_list: List[List[np.ndarray]]) -> List[np.ndarray]:
    avg = []
    for layer_vals in zip(*params_list):
        avg.append(np.mean(np.stack(layer_vals, axis=0), axis=0))
    return avg


def main():
    set_seed(RANDOM_SEED)
    clients_info = build_federated_clients()
    summary = summarize_clients(clients_info)
    summary.to_csv(OUTPUT_DIR / "client_summary.csv", index=False)

    clients = {}
    for cid, info in clients_info.items():
        clients[cid] = AirQualityClient(
            cid=cid,
            train_data=info["train"],
            val_data=info["val"],
            test_data=info["test"],
            input_size=len(FEATURES),
        )

    global_params = next(iter(clients.values())).get_parameters({})
    energy_states = init_energy_states(clients.keys())
    selection_counts = defaultdict(int)
    zones = assign_zones(list(clients.keys()))

    round_records = []
    battery_records = []

    for rnd in range(1, NUM_ROUNDS + 1):
        client_context = {}
        for cid, info in clients_info.items():
            st = energy_states[cid]
            q = float((info["std_pm25"] / (summary["pm25_std"].max() + 1e-8)) + (info["n_train"] / (summary["n_train"].max() + 1e-8))) / 2.0
            u = float((1.0 - info["rain_ratio"]) + (info["mean_pm25"] / (summary["pm25_mean"].max() + 1e-8))) / 2.0
            e = estimate_round_energy(LOCAL_EPOCHS, SPARSITY_RATIO, info["n_train"])
            available = 1 if st.battery > e else 0
            client_context[cid] = {
                "q": q,
                "u": u,
                "e": e,
                "h": st.selected_count,
                "available": available,
                "battery": st.battery,
            }

        selected = solve_client_selection(client_context, zones)
        if not selected:
            selected = sorted(list(clients.keys()))[:4]

        local_params = []
        bytes_uploaded = 0.0
        dense_bytes = 0.0
        round_energy = 0.0

        for cid in selected:
            client = clients[cid]
            params, _, fit_metrics = client.fit(global_params, {"local_epochs": LOCAL_EPOCHS, "sparsity_ratio": SPARSITY_RATIO})
            local_params.append(params)
            bytes_uploaded += fit_metrics["bytes_uploaded"]
            dense_bytes += fit_metrics["bytes_uploaded"] / max(SPARSITY_RATIO, 0.01)
            energy_spent = client_context[cid]["e"]
            round_energy += energy_spent
            hour = (rnd - 1) % 24
            update_battery(energy_states[cid], energy_spent, hour, clients_info[cid]["rain_ratio"])
            energy_states[cid].selected_count += 1
            selection_counts[cid] += 1

        global_params = average_parameters(local_params)

        eval_maes = []
        eval_rmses = []
        for cid, client in clients.items():
            e_mae, _, e_metrics = client.evaluate(global_params, {})
            eval_maes.append(e_mae)
            eval_rmses.append(e_metrics["rmse"])
            battery_records.append({
                "round": rnd,
                "client": cid,
                "battery": energy_states[cid].battery,
                "client_type": energy_states[cid].client_type,
            })

        round_records.append({
            "round": rnd,
            "selected_clients": ";".join(selected),
            "global_mae": float(np.mean(eval_maes)),
            "global_rmse": float(np.mean(eval_rmses)),
            "energy_used": round_energy,
            "bytes_uploaded": bytes_uploaded,
            "dense_bytes": dense_bytes,
            "participation_entropy": participation_entropy(dict(selection_counts)),
        })
        print(f"Round {rnd:02d} | selected={selected} | MAE={round_records[-1]['global_mae']:.4f}")

    metrics_df = pd.DataFrame(round_records)
    metrics_df.to_csv(OUTPUT_DIR / "round_metrics.csv", index=False)

    selection_df = pd.DataFrame([
        {"client": cid, "selected_count": selection_counts[cid], "client_type": energy_states[cid].client_type}
        for cid in sorted(clients.keys())
    ])
    selection_df.to_csv(OUTPUT_DIR / "selection_counts.csv", index=False)

    battery_df = pd.DataFrame(battery_records)
    battery_df.to_csv(OUTPUT_DIR / "battery_trajectories.csv", index=False)

    plot_main_metrics(OUTPUT_DIR / "round_metrics.csv", FIG_DIR)
    plot_selection_frequency(OUTPUT_DIR / "selection_counts.csv", FIG_DIR)
    plot_battery_trajectories(OUTPUT_DIR / "battery_trajectories.csv", FIG_DIR)

    print("Saved outputs to:", OUTPUT_DIR)
    print("Saved figures to:", FIG_DIR)


if __name__ == "__main__":
    main()
