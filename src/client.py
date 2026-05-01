from __future__ import annotations

from collections import OrderedDict
from typing import Dict, Tuple

import flwr as fl
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import BATCH_SIZE, DEVICE, HIDDEN_SIZE, LEARNING_RATE, LOCAL_EPOCHS, NUM_LAYERS, SPARSITY_RATIO
from models.gru_model import GRURegressor
from utils.metrics import mae, rmse
from utils.sparsify import estimate_bytes, topk_sparsify


class AirQualityClient(fl.client.NumPyClient):
    def __init__(self, cid: str, train_data, val_data, test_data, input_size: int):
        self.cid = cid
        self.model = GRURegressor(input_size=input_size, hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS).to(DEVICE)
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.train_loader = self._make_loader(*train_data, shuffle=True)
        self.val_loader = self._make_loader(*val_data, shuffle=False)
        self.test_loader = self._make_loader(*test_data, shuffle=False)

    @staticmethod
    def _make_loader(x, y, shuffle=False):
        ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        for _ in range(config.get("local_epochs", LOCAL_EPOCHS)):
            for xb, yb in self.train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                preds = self.model(xb)
                loss = self.loss_fn(preds, yb)
                loss.backward()
                self.optimizer.step()

        updated = self.get_parameters({})
        sparse = topk_sparsify(updated, config.get("sparsity_ratio", SPARSITY_RATIO))
        bytes_uploaded = estimate_bytes(sparse, config.get("sparsity_ratio", SPARSITY_RATIO))
        return sparse, len(self.train_loader.dataset), {"bytes_uploaded": bytes_uploaded}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        ys, preds = [], []
        with torch.no_grad():
            for xb, yb in self.test_loader:
                xb = xb.to(DEVICE)
                pred = self.model(xb).cpu().numpy()
                preds.append(pred)
                ys.append(yb.numpy())
        y_true = np.concatenate(ys)
        y_pred = np.concatenate(preds)
        client_mae = mae(y_true, y_pred)
        client_rmse = rmse(y_true, y_pred)
        return float(client_mae), len(self.test_loader.dataset), {"rmse": client_rmse, "mae": client_mae}
