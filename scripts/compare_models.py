"""CLI script to compare all evaluated models and select the final best model."""

from config.params import (
    CHECKPOINTS_DIR,
    COMPARISONS_DIR,
    FIGURES_DIR,
    FINAL_MODELS_DIR,
    METRICS_DIR,
    MODEL_NAMES,
)
from src.comparison import (
    build_comparison_table,
    plot_model_comparison,
    select_and_export_best_model,
)


def main() -> None:
    df = build_comparison_table(
        model_names=MODEL_NAMES,
        split_label="test",
        metrics_dir=METRICS_DIR,
        checkpoint_dir=CHECKPOINTS_DIR,
        output_dir=COMPARISONS_DIR,
    )
    if df.empty:
        print("No evaluated model metrics found. Run training and evaluation first.")
        return

    plot_model_comparison(df, split_label="test", figures_dir=FIGURES_DIR)
    winner = select_and_export_best_model(
        df, checkpoint_dir=CHECKPOINTS_DIR, final_dir=FINAL_MODELS_DIR
    )
    print(df.to_string(index=False))
    if winner:
        print(f"\nSelected Best Model: {winner['best_model'].upper()}")


if __name__ == "__main__":
    main()
