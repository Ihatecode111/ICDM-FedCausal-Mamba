"""
FedCausal-Mamba: Scalable Causal State Space Models for High-Frequency Financial Mining under Concept Drifts
Anonymous Submission for ICDM 2026.

This module implements the core components:
1. Causal-Mamba Dual-Brain Fusion (Tri-state Causal Modulation)
2. Federated Causal Information Bottleneck (FCIB)
3. Regime-Aware Evolutionary Federated Routing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ==============================================================================
# 1. Causal-Mamba Adapter (Local Client Architecture)
# ==============================================================================
class CausalMambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_prompt):
        super(CausalMambaBlock, self).__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Eq. (7) Learnable matrices for input x_i
        self.W_delta = nn.Linear(d_model, d_model)
        self.W_B = nn.Linear(d_model, d_state)
        self.W_C = nn.Linear(d_model, d_state)

        # Eq. (7) Learnable matrices for Global Causal Prompt P_G
        self.U_delta = nn.Linear(d_prompt, d_model)
        self.U_B = nn.Linear(d_prompt, d_state)
        self.U_C = nn.Linear(d_prompt, d_state)

        # Pre-conditioning initialization matrix
        self.W_init = nn.Linear(d_prompt, d_state)

    def forward(self, x, P_G):
        """
        Forward pass of Tri-state Causal Modulation.
        x: Local sequence input (Batch, Seq_len, d_model)
        P_G: Global Causal Prompt routed from server (Batch, d_prompt)
        """
        batch_size, seq_len, _ = x.shape

        # 1. Pre-conditioning the initial hidden state (h_0)
        h_t = torch.tanh(self.W_init(P_G))  # (Batch, d_state)

        # 2. Tri-state Causal Modulation (Eq. 7)
        # Note: In practice, P_G is expanded to match seq_len for parallel scan
        P_G_seq = P_G.unsqueeze(1).expand(-1, seq_len, -1)

        # Step size modulation
        delta = F.softplus(self.W_delta(x) + self.U_delta(P_G_seq))

        # Write Gate B: Absorbs local features modulated by global prompt
        B = self.W_B(x) * torch.sigmoid(self.U_B(P_G_seq))

        # Read Gate C: Filters output based on macroscopic causality
        C = self.W_C(x) * torch.sigmoid(self.U_C(P_G_seq))

        # Note: The subsequent parallel associative scan (A_bar, B_bar) is dispatched
        # to the highly optimized `mamba-ssm` CUDA backend in the full pipeline.
        # Here we return the modulated parameters for the SSM state transitions.
        return delta, B, C, h_t


# ==============================================================================
# 2. Federated Causal Information Bottleneck (FCIB)
# ==============================================================================
class FCIB_Loss(nn.Module):
    def __init__(self, beta=0.1, gamma=0.05, lambda_env=0.1):
        super(FCIB_Loss, self).__init__()
        self.beta = beta  # Feature Compression multiplier
        self.gamma = gamma  # Orthogonal Disentanglement multiplier
        self.lambda_env = lambda_env  # Environment Absorption multiplier

    def compute_orthogonal_penalty(self, z_inv, z_spu):
        """
        Calculates the mutual information penalty I(z_inv; z_spu) by measuring
        the Frobenius norm of the cross-covariance matrix.
        """
        z_inv_centered = z_inv - z_inv.mean(dim=0)
        z_spu_centered = z_spu - z_spu.mean(dim=0)
        cov = torch.mm(z_inv_centered.t(), z_spu_centered) / (z_inv.size(0) - 1)
        return torch.norm(cov, p='fro')

    def forward(self, logits, y, mu_inv, logvar_inv, z_inv, z_spu, env_preds, e_k):
        """
        Eq. (3): 4-term Joint Loss for FCIB
        """
        # 1. Predictive Sufficiency (Cross Entropy for Classification Tasks)
        loss_task = F.cross_entropy(logits, y)

        # 2. Feature Compression (KL Divergence pushing z_inv to standard normal)
        loss_kl = -0.5 * torch.sum(1 + logvar_inv - mu_inv.pow(2) - logvar_inv.exp(), dim=1).mean()

        # 3. Orthogonal Disentanglement (Minimize I(z_inv; z_spu))
        loss_ortho = self.compute_orthogonal_penalty(z_inv, z_spu)

        # 4. Environment Absorption (Reconstruct local environment id e_k from z_spu)
        loss_env = F.cross_entropy(env_preds, e_k)

        # Total FCIB Loss
        total_loss = loss_task + (self.beta * loss_kl) + (self.gamma * loss_ortho) + (self.lambda_env * loss_env)

        return total_loss, loss_task, loss_ortho


# ==============================================================================
# 3. Server-Side: Regime-Aware Evolutionary Routing
# ==============================================================================
class EvolutionaryServer:
    def __init__(self, num_clients, tau=3.0, kappa=1.5):
        self.num_clients = num_clients
        self.tau = tau  # OOD triggering threshold
        self.kappa = kappa  # Sigmoid steepness
        self.global_momentum = None  # m_{inv}^{(t-1)}

    def flatten_params(self, param_dict):
        """Utility to flatten client model updates into a 1D vector."""
        return torch.cat([p.flatten() for p in param_dict.values()])

    def compute_anomaly_score(self, S_G_t, historical_mean, historical_cov_inv):
        """
        Computes Mahalanobis distance for the current global market regime S_G_t.
        """
        delta = S_G_t - historical_mean
        mahalanobis_sq = torch.matmul(torch.matmul(delta, historical_cov_inv), delta.t())
        return torch.sqrt(mahalanobis_sq).item()

    def evolutionary_aggregation(self, client_updates, client_profiles, S_G_t, data_priors, anomaly_score):
        """
        Eq. (4), (5), (6): Dynamic Evolutionary Routing Aggregation
        """
        # Eq. (4) Regime Change Detection & Gating
        alpha_t = torch.sigmoid(torch.tensor(self.kappa * (anomaly_score - self.tau)))

        weights = []
        for k in range(self.num_clients):
            delta_theta_k = self.flatten_params(client_updates[k])

            # Eq. (5) Evolutionary Fitness (Cosine alignment with global momentum)
            if self.global_momentum is not None:
                fitness_k = F.cosine_similarity(delta_theta_k.unsqueeze(0), self.global_momentum.unsqueeze(0)).item()
            else:
                fitness_k = 0.0  # Initial round

            # Profile alignment with current regime
            sim_P_S = F.cosine_similarity(client_profiles[k].unsqueeze(0), S_G_t.unsqueeze(0)).item()

            # Eq. (6) Prior-scaled adaptive weighting
            v_k = (1 - alpha_t.item()) * sim_P_S + alpha_t.item() * fitness_k
            weights.append(v_k)

        # Softmax Pareto Dynamics
        weights = torch.tensor(weights)
        exp_weights = torch.exp(weights) * torch.tensor(data_priors)
        normalized_weights = exp_weights / exp_weights.sum()

        # Aggregate parameters
        global_update = {name: torch.zeros_like(param) for name, param in client_updates[0].items()}
        for k in range(self.num_clients):
            for name in global_update.keys():
                global_update[name] += client_updates[k][name] * normalized_weights[k]

        # Update global momentum (Exponential Moving Average)
        flat_global = self.flatten_params(global_update)
        if self.global_momentum is None:
            self.global_momentum = flat_global
        else:
            self.global_momentum = 0.9 * self.global_momentum + 0.1 * flat_global

        return global_update, normalized_weights