"""CLI wrapper that regenerates active corrected evaluation artifacts."""

from scripts.assemble_corrected_results import assemble


def main() -> None:
    assemble()


if __name__ == "__main__":
    main()
