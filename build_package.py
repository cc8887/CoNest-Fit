"""Build a portable MaixCAM2 application ZIP for CoNest Fit (`id: conest_fit`)."""
import argparse
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
FILES = (
    "app.yaml",
    "main.py",
    "exercise_catalog.py",
    "pose_tracker.py",
    "workout_engine.py",
    "workout_log.py",
    "fitness_ui.py",
    "catalog_data.json",
    "icon.png",
)


def package(output: Path) -> None:
    prefix = "apps/conest_fit/"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(HERE / name, prefix + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.output)
    print(f"Built {args.output} ({args.output.stat().st_size} bytes)")
