from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import flwr as fl
from flwr.common import FitIns, Parameters, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from config import K_CLIENTS_PER_ROUND, LOCAL_EPOCHS, SPARSITY_RATIO
from optimization.ilp_selector import solve_client_selection


class ContextAwareFedAvg(FedAvg):
    def __init__(self, client_context: Dict[str, dict], active_zones: Dict[str, List[str]] | None = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client_context = client_context
        self.active_zones = active_zones or {}
        self.last_selected: List[str] = []

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        available_clients = list(client_manager.all().values())
        available_ids = {c.cid for c in available_clients}
        filtered_context = {
            cid: ctx for cid, ctx in self.client_context.items()
            if cid in available_ids
        }
        if len(filtered_context) < K_CLIENTS_PER_ROUND:
            selected_ids = list(filtered_context.keys())
        else:
            selected_ids = solve_client_selection(filtered_context, self.active_zones)
        self.last_selected = selected_ids

        selected_clients = [client_manager.all()[cid] for cid in selected_ids if cid in client_manager.all()]
        fit_config = {
            "local_epochs": LOCAL_EPOCHS,
            "sparsity_ratio": SPARSITY_RATIO,
            "server_round": server_round,
        }
        fit_ins = FitIns(parameters, fit_config)
        return [(client, fit_ins) for client in selected_clients]

    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ):
        clients = list(client_manager.all().values())
        eval_ins = fl.common.EvaluateIns(parameters, {})
        return [(client, eval_ins) for client in clients]
