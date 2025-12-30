# Transformer Training Pipeline

## Data Generation

Simulates a bouncing ball in a box (Box2D) and exports per-rollout frame sequences plus initial velocity metadata into a JSON index.

```
python generate_sequences.py
```

**Parameters**

* `--config`: YAML config for scene geometry and scale (e.g., `ppm`, `w`, `h`, `wall_thickness`, `ball_radius`)
* `--out_folder`: Output directory for rendered frames
* `--out_json`: Output JSON index: `{context: [frame0_path, vx0, vy0], traj: [frame1_path, ...]}`
* `--num`: Number of rollouts to generate
* `--seed`: Random seed for reproducibility

## Preprocessing

Encodes all frames into VAE latents and rewrites the dataset JSON so `context` / `traj` store serialized latent vectors instead of image paths.

```
python preprocess.py
```

**Parameters**

* `--config`: YAML config (must define `latent_dim`)
* `--data_json`: Input JSON from `generate_sequences.py`
* `--model_path`: Trained VAE weights (`.pth`) used for encoding
* `--out_json`: Output latent-space JSON

## Training

Trains a Transformer dynamics model to predict future latent trajectories from `context` and latent history (MSE + AdamW + cosine LR). Saves checkpoints and `base.pth`.

```
python train_transformer.py
```

**Parameters**

* `--config`: YAML config (used to read `latent_dim`)
* `--data_json`: Latent trajectory JSON for training
* `--model_folder`: Output directory for checkpoints and final model
* `--batch_size`: Training batch size
* `--epochs`: Number of training epochs
* `--lr`: Initial learning rate (cosine annealed)
* `--seed`: Random seed for reproducibility

## Fine-tuning (Unrolled)

Fine-tunes a pre-trained model with an unrolled multi-step objective (up to `K`) to reduce exposure bias. Saves checkpoints and `unrolled.pth`.

```
python fine_tune_transformer.py
```

**Parameters**

* `--config`: YAML config (used to read `latent_dim`)
* `--data_json`: Latent trajectory JSON for fine-tuning
* `--model_path`: Base model weights (`base.pth`)
* `--model_folder`: Output directory for unrolled checkpoints and final model
* `--batch_size`: Fine-tuning batch size
* `--epochs`: Fine-tuning epochs (`k = min(K, epoch)`)
* `--lr`: Fine-tuning learning rate
* `--K`: Maximum unroll horizon
* `--stop_grad_history`: Detach predictions before feedback (more stable, less BPTT-through-time)
* `--seed`: Random seed for reproducibility

## Evaluation

Reports both teacher-forced MSE (ground-truth history) and autoregressive MSE (model rollouts) on latent trajectories.

```
python eval_transformer.py
```

**Parameters**

* `--config`: YAML config (used to read `latent_dim`)
* `--data_json`: Latent trajectory JSON for evaluation
* `--model_path`: Model weights (`base.pth` / `unrolled.pth`)
* `--batch_size`: Evaluation batch size
