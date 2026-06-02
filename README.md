# FedCausal-Mamba

**Anonymous Code Repository for ICDM 2026 Submission**
*Title: Scalable Causal State Space Models for High-Frequency Financial Mining under Concept Drifts*

## 📜 Reproducibility & Anonymity Statement

To adhere to the Triple-Blind review policy and facilitate a seamless review process, we have carefully structured this repository to balance rigorous reproducibility with practical constraints:

1. **Datasets:** Our evaluations utilize public benchmarks (StockNet and FinCausal). Given the massive volume of the raw text corpus (GBs) and the tokenized caches, embedding the full datasets within this repository is impractical. Therefore, we provide the complete data parsing logic in `data_loader.py` and offer a seamless **Sandbox Mode** (`--use_mock_data True`).
2. **Pre-trained Models:** The backbone utilized in our framework (e.g., LLaMA-3-8B) cannot be hosted here due to storage limitations on anonymous platforms.
3. **Training & Evaluation:** We provide the **complete, end-to-end federated training loop and evaluation scripts** to satisfy Checklist Items 4.2 and 4.3. Reviewers can verify the structural integrity, tensor flow, and backpropagation of our mathematical innovations (Eq. 1-7) directly via the Sandbox Mode.

---

## ⚙️ Core Architecture Modules

The implementation of our theoretical contributions resides in `fedcausal_mamba.py`:
- **`CausalMambaBlock`**: Implements the Tri-state Causal Modulation (Eq. 7) for $O(N)$ linear-time processing, governed by the global causal prompt.
- **`FCIB_Loss`**: Implements the 4-term joint loss for the Federated Causal Information Bottleneck (Eq. 3), including orthogonal disentanglement.
- **`EvolutionaryServer`**: Contains the logic for Regime-Aware Evolutionary Routing, Mahalanobis anomaly detection, and Pareto dynamics (Eq. 4-6).

## 🛠️ Requirements & Installation

The framework is built on PyTorch and requires the optimized `mamba-ssm` CUDA backend for the state space model.

```bash
# Create and activate conda environment
conda create -n fedcausal python=3.10 -y
conda activate fedcausal

# Install PyTorch (Ensure CUDA compatibility, e.g., CUDA 12.1)
conda install pytorch==2.1.2 torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# Install Mamba backend dependencies
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
