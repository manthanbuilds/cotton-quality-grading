"""Run the whole project:  python run_all.py     (from the project root folder)

Simulate data (if none) -> EDA -> HVI models -> image CNN -> fusion network -> comparison.
To use your own data instead:  COTTON_DATA_DIR=data/real python run_all.py
"""
from src import compare, config, eda, simulate, train_fusion, train_image, train_tabular


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


if __name__ == "__main__":
    banner("1/6  Data")
    if (config.DATA_DIR / "samples.csv").exists():
        print(f"Using existing data in {config.DATA_DIR}")
    else:
        simulate.main()
    banner("2/6  Exploratory data analysis")
    eda.main()
    banner("3/6  HVI-only models")
    train_tabular.main()
    banner("4/6  Image-only CNN")
    train_image.main()
    banner("5/6  Fusion network (image + HVI)")
    train_fusion.main()
    banner("6/6  Comparing all models")
    compare.main()
