# Transformer-based recommendation system (BST)

Rating prediction on the [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dataset using the [Behavior Sequence Transformer (BST)](https://arxiv.org/abs/1905.06874) model in Keras / TensorFlow.

The model predicts how a user will rate a target movie from their watch history: a sequence of previously watched `movie_ids`, the `ratings` given to them, the user's profile (`sex`, `age_group`, `occupation`), and each movie's `genres`.

This implementation differs from the original paper in two ways:
- genres are fused directly into each movie's embedding instead of being a separate auxiliary feature
- each sequence movie's embedding is scaled by its rating (after adding a positional embedding) before self-attention

## Data pipeline

![Data preparation pipeline](images/data_pipeline.svg)

Raw `users.dat`, `movies.dat`, and `ratings.dat` files are cleaned, grouped by user, and cut into fixed-length rating sequences (`sequence_length=4`, `step_size=2`), then split 85/15 into train/test CSVs — about 498,623 sequences in total.

## Feature encoding

![Feature encoding](images/feature_encoding.svg)

`encode_input_features()` embeds user attributes into `encoded_other_features`, and embeds each movie (fused with its genre vector, position-weighted, and scaled by rating) into `encoded_transformer_features`, with the target movie appended at the end of the sequence.

## Model architecture

![Model architecture](images/model_architecture.svg)

The transformer sequence goes through multi-head self-attention (3 heads) and a feed-forward block, each followed by add-and-normalize. The flattened output is concatenated with the user context features and passed through an MLP head (Dense 256 → 128, batch norm, dropout) to a single predicted rating.

## Training results

![Training loss and MAE](images/training_curves.svg)

Trained with Adagrad (`lr=0.01`) on MSE loss. MAE drops quickly in the first ~100 steps, then declines gradually — converging to roughly **0.7 MAE** on the test set after full training, meaning predictions are typically within less than a star of the true rating.

## Requirements

- Python 3.11+
- TensorFlow 2.4+ (Keras 3, `KERAS_BACKEND=jax` or `tensorflow`)
- pandas, numpy

## Run

```bash
python train_bst.py
```

## References

- Chen et al., [Behavior Sequence Transformer for E-commerce Recommendation in Alibaba](https://arxiv.org/abs/1905.06874)
- [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/)
