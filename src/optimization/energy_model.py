from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from config import BATTERY_MAX, BASE_TRAIN_ENERGY, BASE_COMM_ENERGY, SOLAR_PROFILE


@dataclass
class ClientEnergyState:
    client_id: str
    client_type: str
    battery: float
    selected_count: int = 0


def init_energy_states(client_ids):
    states: Dict[str, ClientEnergyState] = {}
    ids = list(client_ids)
    for idx, client_id in enumerate(ids):
        if idx < 4:
            ctype = "grid"
            battery = BATTERY_MAX
        elif idx < 8:
            ctype = "battery"
            battery = 80.0
        else:
            ctype = "solar"
            battery = 70.0
        states[client_id] = ClientEnergyState(client_id=client_id, client_type=ctype, battery=battery)
    return states


def estimate_round_energy(local_epochs: int, sparsity_ratio: float, n_samples: int) -> float:
    train_energy = BASE_TRAIN_ENERGY * local_epochs * max(1.0, n_samples / 1000.0)
    comm_energy = BASE_COMM_ENERGY * max(sparsity_ratio, 0.05)
    return train_energy + comm_energy


def solar_harvest(hour: int, rain_ratio: float) -> float:
    base = SOLAR_PROFILE.get(hour % 24, 0.0)
    attenuation = max(0.3, 1.0 - rain_ratio)
    return 5.0 * base * attenuation


def update_battery(state: ClientEnergyState, energy_spent: float, hour: int, rain_ratio: float):
    harvest = solar_harvest(hour, rain_ratio) if state.client_type == "solar" else 0.0
    if state.client_type == "grid":
        state.battery = BATTERY_MAX
    else:
        state.battery = max(0.0, min(BATTERY_MAX, state.battery - energy_spent + harvest))
    return harvest
