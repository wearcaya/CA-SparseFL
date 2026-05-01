from __future__ import annotations

from typing import Dict, List

import pulp

from config import ALPHA_Q, BETA_U, GAMMA_E, DELTA_H, ENERGY_BUDGET, K_CLIENTS_PER_ROUND


def solve_client_selection(client_context: Dict[str, dict], active_zones: Dict[str, List[str]] | None = None) -> List[str]:
    prob = pulp.LpProblem("ca_sparsefl_selection", pulp.LpMaximize)
    x = {cid: pulp.LpVariable(f"x_{cid}", lowBound=0, upBound=1, cat="Binary") for cid in client_context}

    prob += pulp.lpSum(
        x[cid] * (
            ALPHA_Q * client_context[cid]["q"] +
            BETA_U * client_context[cid]["u"] -
            GAMMA_E * client_context[cid]["e"] -
            DELTA_H * client_context[cid]["h"]
        )
        for cid in client_context
    )

    prob += pulp.lpSum(x[cid] for cid in client_context) == min(K_CLIENTS_PER_ROUND, len(client_context))
    prob += pulp.lpSum(x[cid] * client_context[cid]["e"] for cid in client_context) <= ENERGY_BUDGET

    for cid, ctx in client_context.items():
        prob += x[cid] <= int(ctx["available"])
        prob += x[cid] * ctx["e"] <= max(ctx["battery"], 0.0)

    if active_zones:
        for _, zone_clients in active_zones.items():
            valid = [cid for cid in zone_clients if cid in x]
            if valid:
                prob += pulp.lpSum(x[cid] for cid in valid) >= 1

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    selected = [cid for cid in client_context if x[cid].value() is not None and x[cid].value() > 0.5]
    return selected
