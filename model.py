import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from model_config import *

class ConditionalLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = N_LAYERS,
        dropout: float = DROPOUT,
        n_indices: int = N_INDICES,
        embed_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.fc = nn.Linear(hidden_size, 1)

        # Separate embeddings for h and c — exact thesis design
        self.h_state = nn.Embedding(num_embeddings=n_indices, embedding_dim=embed_dim)
        self.c_state = nn.Embedding(num_embeddings=n_indices, embedding_dim=embed_dim)
        self.h_state_proj = nn.Linear(embed_dim, hidden_size)
        self.c_state_proj = nn.Linear(embed_dim, hidden_size)

    def forward(self, x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        h_emb  = self.h_state(index)                              # (batch, embed_dim)
        c_emb  = self.c_state(index)
        h_proj = self.h_state_proj(h_emb)                        # (batch, hidden_size)
        c_proj = self.c_state_proj(c_emb)

        # (num_layers, batch, hidden_size)
        h0 = h_proj.unsqueeze(0).repeat(self.num_layers, 1, 1)
        c0 = c_proj.unsqueeze(0).repeat(self.num_layers, 1, 1)

        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]          # last time step
        return self.fc(out).squeeze(-1)


# ── Training ─────────────────────────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    idx_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    idx_val: np.ndarray,
    progress_callback=None,   # optional callable(epoch, total, train_loss, val_loss)
) -> ConditionalLSTM:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_size = X_train.shape[2]
    model = ConditionalLSTM(input_size=input_size).to(device)

    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=LR)


    # Build datasets
    def make_loader(X, y, idx, shuffle):
        ds = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(idx, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = make_loader(X_train, y_train, idx_train, shuffle=True)
    val_loader   = make_loader(X_val,   y_val,   idx_val,   shuffle=False)

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS,
        pct_start=PCT_START,
        anneal_strategy="cos",
        div_factor=DIV_FACTOR,
        final_div_factor=FINAL_DIV,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        # train
        model.train()
        train_losses = []
        for Xb, yb, ib in train_loader:
            Xb, yb, ib = Xb.to(device), yb.to(device), ib.to(device)
            optimizer.zero_grad()
            pred = model(Xb, ib)
            loss = criterion(pred.view(-1), yb.view(-1))
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_losses.append(loss.item())
        avg_train = float(np.mean(train_losses))

        # validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for Xb, yb, ib in val_loader:
                Xb, yb, ib = Xb.to(device), yb.to(device), ib.to(device)
                pred = model(Xb, ib)
                val_losses.append(criterion(pred.view(-1), yb.view(-1)).item())
        avg_val = float(np.mean(val_losses))

        if progress_callback:
            progress_callback(epoch, EPOCHS, avg_train, avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    return model.cpu()


# ── Persistence ───────────────────────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def save_model(model: ConditionalLSTM, scalers: dict, meta: dict):
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "conditional_lstm.pt"))
    with open(os.path.join(MODEL_DIR, "scalers.pkl"), "wb") as f:
        pickle.dump(scalers, f)
    with open(os.path.join(MODEL_DIR, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)


def load_model(input_size: int):
    weights_path = os.path.join(MODEL_DIR, "conditional_lstm.pt")
    scalers_path  = os.path.join(MODEL_DIR, "scalers.pkl")
    meta_path    = os.path.join(MODEL_DIR, "meta.pkl")

    for p in [weights_path, scalers_path, meta_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing model file: {p}")
    model = ConditionalLSTM(input_size=input_size)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    with open(scalers_path, "rb") as f:
        scalers = pickle.load(f)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return model, scalers, meta


def model_exists() -> bool:
    return all(
        os.path.exists(os.path.join(MODEL_DIR, f))
        for f in ["conditional_lstm.pt", "scalers.pkl", "meta.pkl"]
    )


# ── Inference ─────────────────────────────────────────────────────────────────

def predict(model: ConditionalLSTM, X: np.ndarray, index_ids: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X,          dtype=torch.float32)
        idx_t = torch.tensor(index_ids,  dtype=torch.long)
        preds = model(X_t, idx_t)
    return preds.cpu().numpy()
