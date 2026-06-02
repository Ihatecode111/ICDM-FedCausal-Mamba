"""
Main Federated Learning Loop for FedCausal-Mamba.
Executes distributed client updates, FCIB causal disentanglement,
and server-side Evolutionary Routing.
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, accuracy_score

from fedcausal_mamba import CausalMambaBlock, FCIB_Loss, EvolutionaryServer
from data_loader import get_dataloaders


class FedCausalClientModel(nn.Module):
    """
    Wraps the local causal encoder and the Mamba adapter for client-side processing.
    """

    def __init__(self, d_model, d_state, d_prompt, num_envs=10, num_classes=2):
        super(FedCausalClientModel, self).__init__()
        # Mock LLM Encoder mapping raw embeddings to latent space Z
        self.encoder = nn.Linear(d_model, d_model)

        # Invariant and Spurious projections
        self.proj_inv = nn.Linear(d_model, d_model // 2)
        self.proj_spu = nn.Linear(d_model, d_model // 2)

        # Mamba Adapter
        self.mamba_adapter = CausalMambaBlock(d_model // 2, d_state, d_prompt)

        # Classifiers for FCIB
        self.task_head = nn.Linear(d_model // 2, num_classes)
        self.env_head = nn.Linear(d_model // 2, num_envs)

    def forward(self, x, P_G):
        z_base = torch.relu(self.encoder(x))

        # Disentangle latent variables
        z_inv = self.proj_inv(z_base).mean(dim=1)  # Pooling for simplicity
        z_spu = self.proj_spu(z_base).mean(dim=1)

        # Mamba modulation (Applying global prompt to local features)
        delta, B, C, h_t = self.mamba_adapter(self.proj_inv(z_base), P_G)

        # Predictions
        logits = self.task_head(z_inv)
        env_preds = self.env_head(z_spu)

        # Mock VAE parameters for FCIB KL-divergence
        mu_inv = torch.zeros_like(z_inv)
        logvar_inv = torch.zeros_like(z_inv)

        return logits, env_preds, z_inv, z_spu, mu_inv, logvar_inv


def train_client(args, client_id, model, global_prompt, fcib_criterion):
    """Executes local epochs for a single federated client."""
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    dataloader = get_dataloaders(args, client_id=client_id)

    for epoch in range(args.local_epochs):
        for x, y, e_k in dataloader:
            optimizer.zero_grad()
            logits, env_preds, z_inv, z_spu, mu_inv, logvar_inv = model(x, global_prompt)

            # Compute Eq. 3
            loss, _, _ = fcib_criterion(logits, y, mu_inv, logvar_inv, z_inv, z_spu, env_preds, e_k)
            loss.backward()
            optimizer.step()

    # Return updated state dict (in practice, only returning Z_inv parameters)
    return {k: v.cpu() for k, v in model.state_dict().items()}


def evaluate_global(args, model, global_prompt):
    """Evaluates the aggregated global model on the test set."""
    model.eval()
    dataloader = get_dataloaders(args, client_id=None)  # Global test loader
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y, _ in dataloader:
            logits, _, _, _, _, _ = model(x, global_prompt)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.numpy())
            all_labels.extend(y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    return acc, f1


def main():
    parser = argparse.ArgumentParser(description="FedCausal-Mamba Training Loop")
    parser.add_argument('--dataset', type=str, default='stocknet')
    parser.add_argument('--use_mock_data', type=bool, default=True, help="Run sandbox test without real data")
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--num_clients', type=int, default=10)
    parser.add_argument('--global_rounds', type=int, default=50)
    parser.add_argument('--local_epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)

    # Model dims
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_state', type=int, default=64)
    parser.add_argument('--d_prompt', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=2048)
    args = parser.parse_args()

    print(f"--- Starting FedCausal-Mamba Sandbox ---")
    print(f"Mock Data Mode: {args.use_mock_data}")

    # Initialize Global Server & Loss
    server = EvolutionaryServer(num_clients=args.num_clients)
    fcib_criterion = FCIB_Loss(beta=0.1, gamma=0.05, lambda_env=0.1)

    # Initialize Global Model
    global_model = FedCausalClientModel(args.d_model, args.d_state, args.d_prompt)
    global_prompt = torch.randn(args.batch_size, args.d_prompt)  # Simulated macroscopic prompt

    # Federated Loop
    for t in range(1, args.global_rounds + 1):
        client_updates = []
        client_profiles = []  # Latent profile P_k

        # Simulate Parallel Client Training
        for k in range(args.num_clients):
            # Send global params to client
            local_model = FedCausalClientModel(args.d_model, args.d_state, args.d_prompt)
            local_model.load_state_dict(global_model.state_dict())

            update_dict = train_client(args, k, local_model, global_prompt, fcib_criterion)
            client_updates.append(update_dict)
            client_profiles.append(torch.randn(args.d_model // 2))  # Mock profile vector

        # Server-side Regime Change Detection (Eq. 4)
        mock_S_G_t = torch.randn(args.d_model // 2)
        mock_historical_mean = torch.zeros(args.d_model // 2)
        mock_cov_inv = torch.eye(args.d_model // 2)
        anomaly_score = server.compute_anomaly_score(mock_S_G_t, mock_historical_mean, mock_cov_inv)

        # Evolutionary Aggregation (Eq. 5, 6)
        data_priors = [1.0 / args.num_clients] * args.num_clients
        global_state, weights = server.evolutionary_aggregation(
            client_updates, client_profiles, mock_S_G_t, data_priors, anomaly_score
        )

        global_model.load_state_dict(global_state)

        # Evaluation
        if t % 5 == 0 or t == 1:
            acc, f1 = evaluate_global(args, global_model, global_prompt)
            print(f"Round {t:02d} | Anomaly Score: {anomaly_score:.2f} | Test Acc: {acc:.4f} | F1: {f1:.4f}")


if __name__ == "__main__":
    main()