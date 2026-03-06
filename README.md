# Unsupervised Semantic Segmentation with Hierarchical Attention + KMeans

A research-oriented pipeline for **unsupervised semantic segmentation** — no pixel-level labels, no human annotation. The model discovers meaningful image regions entirely on its own through self-supervised contrastive learning and iterative clustering.

---

## The Idea

Traditional semantic segmentation requires thousands of manually labeled images. This project asks:

> *Can a model learn to segment images into meaningful regions without ever being told what those regions are?*

The answer is yes — by combining a hierarchical attention encoder, SimCLR-style contrastive learning, DeepCluster-style pseudo-label training, and graph-based spatial refinement, the model learns to group pixels into coherent segments from raw images alone.

---

## How It Works

**1. Encode** — A hierarchical multi-head attention encoder processes the image at two levels simultaneously: local texture (edges, patterns) and global context (sky, ground, objects).

**2. Contrast** — SimCLR NT-Xent loss trains the encoder to pull similar patches together and push different patches apart, with no labels required.

**3. Cluster** — After a warmup phase, KMeans groups the learned token features into K clusters. These become pseudo-labels for the next training round (DeepCluster-style). The model alternates between refreshing cluster assignments and training against them.

**4. Regularize** — Two additional losses prevent degenerate solutions:
- **Spatial smoothness**: neighboring pixels should belong to the same segment unless there is a strong reason otherwise
- **Entropy regularization**: all K clusters must be used; no single cluster is allowed to absorb everything

**5. Refine** — At inference time, a grid-graph smoothing pass cleans up noisy boundaries for more coherent final segments.

---

## Results on BSDS500

Trained for **30 epochs** on CPU at **image size 64×64**, evaluated on the validation split:

| Metric | Score |
|---|---|
| NMI | **0.2438** |
| ARI | **0.1445** |
| Pixel Accuracy | 0.0818 |
| Boundary Precision | **0.1973** |
| Boundary Recall | **0.2689** |

> Baseline before fixes (1 epoch, collapsed training): NMI=0.00, ARI=0.00, pixel accuracy=0.048.

<img width="332" height="115" alt="Screenshot 2026-03-06 033533" src="https://github.com/user-attachments/assets/c5db4f8b-d844-4fc2-b7a2-15125f68e3bd" />

These results are a **CPU-only baseline**. Retraining on GPU at image size 128 with 50+ epochs is expected to push boundary precision/recall above 0.35.

---

## Project Structure

```
segmentation_att_kmeans/
│
├── segmentation_pipeline/
│   ├── model.py            # Hierarchical attention autoencoder
│   ├── losses.py           # Reconstruction, SimCLR, DeepCluster, smoothness, entropy losses
│   ├── train.py            # Training loop with warmup + pseudo-label updates
│   ├── evaluate.py         # Inference, refinement, metrics, artifacts
│   ├── evaluation.py       # NMI, ARI, pixel accuracy, boundary metrics
│   ├── graph_refinement.py # Grid-graph smoothing refinement
│   ├── visualization.py    # UMAP/t-SNE latent maps + segmentation overlays
│   ├── data.py             # Dataset loading and augmentation
│   └── config.py           # Hyperparameter dataclass
│
├── scripts/
│   ├── train.py            # Command-line training entrypoint
│   └── evaluate.py         # Command-line evaluation entrypoint
│
├── data/
│   └── bsds_prepared/      # BSDS500 split into train / val / test
│
├── outputs/
│   ├── train/              # Saved weights + config
│   └── eval/               # Overlay images + latent cluster plots
│
├── prepare_data.py         # BSDS500 preparation script
└── requirements.txt
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ recommended. All operations are CPU-compatible; no GPU required.

---

## Dataset

### BSDS500 (used in this project)

Prepare the Berkeley Segmentation Dataset:

```bash
python prepare_data.py
```

This populates `data/bsds_prepared/` with `train/`, `val/`, and `test/` splits, each containing `images/` and `masks/` subdirectories.

### Custom Dataset

```
data/custom/
  images/
    0001.jpg
    0002.jpg
  masks/          # optional — only needed for evaluation metrics
    0001.png
    0002.png
```

When masks are absent, evaluation still produces visualizations.

---

## Training

```bash
python -m scripts.train \
  --data_root data/bsds_prepared/train \
  --output_dir outputs/train \
  --epochs 30 \
  --image_size 64 \
  --batch_size 2 \
  --num_clusters 8
```

**Key hyperparameters** (set in `segmentation_pipeline/config.py`):

| Parameter | Default | Description |
|---|---|---|
| `warmup_epochs` | 5 | Epochs of contrastive-only training before clustering starts |
| `kmeans_update_interval` | 5 | How often pseudo-labels are refreshed after warmup |
| `entropy_weight` | 0.5 | Collapse-prevention strength; raise to 1.0 if clusters collapse |
| `temperature` | 0.2 | SimCLR contrastive loss temperature |
| `num_clusters` | 8 | Number of output segments |

**Recommended settings by hardware:**

| Hardware | `image_size` | `batch_size` | `epochs` |
|---|---|---|---|
| CPU (weak) | 64 | 2 | 30 |
| CPU (strong) | 96 | 4 | 40 |
| GPU (Colab T4) | 128 | 8 | 50+ |

---

## Evaluation

```bash
python -m scripts.evaluate \
  --data_root data/bsds_prepared/val \
  --checkpoint outputs/train/model.weights.h5 \
  --output_dir outputs/eval \
  --image_size 64 \
  --batch_size 2 \
  --num_clusters 8
```

Outputs:
- `outputs/eval/overlay_XXXX.png` — segmentation overlays for each image
- `outputs/eval/latent_clusters.png` — UMAP/t-SNE visualization of the learned latent space
- Console metrics (NMI, ARI, pixel accuracy, boundary precision/recall) if masks are available
<img width="1080" height="900" alt="latent_clusters" src="https://github.com/user-attachments/assets/96de111b-d468-4df5-a1ab-44d454f7d175" />
<img width="900" height="900" alt="overlay_0004" src="https://github.com/user-attachments/assets/4456e357-4d5d-4311-a1c5-9d4b089aa779" />



---

## Training Dynamics

A healthy training run looks like this:

```
# Warmup phase — contrastive + reconstruction only
Epoch  1/30 [warmup] con=6.58  rec=0.058  clu=0.000  entropy=0.000
Epoch  5/30 [warmup] con=5.45  rec=0.036  clu=0.000  entropy=0.000

# Clustering kicks in — clu spikes then drops as model adapts
Epoch  6/30 [train]  con=5.42  clu=0.534  smooth=0.026  entropy=-1.787
Epoch 10/30 [train]  con=5.12  clu=0.159  smooth=0.034  entropy=-1.767

# KMeans refresh — brief spike, smaller each time = convergence
Epoch 11/30 [train]  con=5.39  clu=1.551  (KMeans refresh)
Epoch 15/30 [train]  con=5.02  clu=0.207  smooth=0.038  entropy=-1.780

# Final convergence
Epoch 30/30 [train]  con=4.81  clu=0.157  smooth=0.042  entropy=-1.853
```
<img width="1901" height="1029" alt="Screenshot 2026-03-06 033556" src="https://github.com/user-attachments/assets/9848d997-6359-4d9b-8d45-f9151e7f0d37" />

Warning signs to watch for:
- `clu` dropping instantly to 0.000 → cluster collapse, increase `entropy_weight`
- KMeans refresh spikes growing larger each time → learning is unstable, reduce `learning_rate`
- One cluster absorbing 80%+ of pixels → increase `entropy_weight` to 1.0

---

## Google Colab

For faster training, clone and run on a free Colab GPU:

```python
!git clone https://github.com/Ayoub-Elkhaiari/Unsupervised-Semantic-Segmentation-with-Hierarchical-Attention-KMeans.git
%cd Unsupervised-Semantic-Segmentation-with-Hierarchical-Attention-KMeans
!pip install -r requirements.txt

!python -m scripts.train \
  --data_root data/bsds_prepared/train \
  --epochs 50 \
  --image_size 128 \
  --batch_size 8 \
  --num_clusters 8
```

A 50-epoch run at image_size=128 takes ~10 minutes on a T4 GPU vs ~2.5 hours on CPU.

---

## References

- [SimCLR: A Simple Framework for Contrastive Learning](https://arxiv.org/abs/2002.05709) — Chen et al., 2020
- [DeepCluster: Deep Clustering for Unsupervised Learning](https://arxiv.org/abs/1807.05520) — Caron et al., 2018
- [BSDS500: Contour Detection and Hierarchical Image Segmentation](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) — Arbelaez et al., 2011
- [UMAP: Uniform Manifold Approximation and Projection](https://arxiv.org/abs/1802.03426) — McInnes et al., 2018
