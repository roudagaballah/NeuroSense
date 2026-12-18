"""CLI script to extract and scale handcrafted features for the ANN model."""

from src.features_extraction import build_and_save_features


def main() -> None:
    res = build_and_save_features()
    print(
        f"Feature extraction complete -> Train: {res['X_train'].shape}, "
        f"Val: {res['X_val'].shape}, Test: {res['X_test'].shape}"
    )


if __name__ == "__main__":
    main()
