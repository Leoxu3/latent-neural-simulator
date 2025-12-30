# VAE Training Pipeline

## Data Generation

Generates a synthetic *ball-in-box* image dataset using an off-screen Pygame renderer. Scene geometry and rendering parameters are defined via a YAML config.

```
python generate_images.py
```

**Parameters**

* `--config`: YAML config file specifying environment and rendering settings
* `--out_folder`: Output directory for generated images
* `--num`: Number of images to generate
* `--seed`: Random seed for reproducibility

## Training

Trains a Variational Autoencoder (VAE) on the generated dataset using L1 reconstruction loss with foreground weighting and a KL term with linear warm-up. Model checkpoints and the final `vae.pth` are saved to disk.

```
python train_vae.py
```

**Parameters**

* `--config`: YAML config file (must define `latent_dim`)
* `--data_folder`: Directory containing training images
* `--model_folder`: Output directory for checkpoints and final model
* `--batch_size`: Training batch size
* `--epochs`: Number of training epochs
* `--lr`: Initial learning rate (cosine annealed)
* `--alpha`: Foreground reconstruction weight
* `--warmup_epochs`: KL warm-up duration
* `--seed`: Random seed for reproducibility

## Evaluation

Evaluates a trained VAE by computing average L1 reconstruction loss and optionally saving original vs. reconstructed image grids for qualitative analysis.

```
python eval_vae.py
```

**Parameters**

* `--config`: YAML config file (must define `latent_dim`)
* `--data_folder`: Directory containing evaluation images
* `--model_path`: Path to trained VAE weights (`.pth`)
* `--batch_size`: Evaluation batch size
* `--show_images`: Number of batches to visualize
* `--out_folder`: Output directory for saved reconstructions
