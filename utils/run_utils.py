import json
import shutil
from pathlib import Path

import config


def _resolve(path):
    return Path(path).resolve()


def reset_run_dir(stage_name):
    run_root = _resolve(config.run_path)
    run_dir = run_root / stage_name
    run_root.mkdir(parents=True, exist_ok=True)

    if run_dir.exists():
        if run_root not in run_dir.parents:
            raise ValueError(f"Refuse to delete path outside {run_root}: {run_dir}")
        shutil.rmtree(run_dir)

    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def save_model_structure(run_dir, model, args=None, extra=None):
    run_dir = Path(run_dir)
    with open(run_dir / "model_structure.txt", "w", encoding="utf-8") as f:
        f.write(str(model))
        f.write("\n")

    metadata = {}
    if args is not None:
        metadata["args"] = vars(args)
    if extra is not None:
        metadata["extra"] = extra

    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def write_values(path, values):
    with open(path, "w", encoding="utf-8") as f:
        f.write(" ".join(str(v) for v in values))
        if values:
            f.write("\n")


def plot_curve(values, title, ylabel, path):
    if not values:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = list(range(1, len(values) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(x, values, marker="o", linewidth=1.8)
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def resolve_model_path(path, stage_name):
    model_path = Path(path)
    if model_path.is_file():
        return str(model_path)

    if model_path.is_dir():
        candidates = [
            model_path / "checkpoints" / f"model_{stage_name}_best.pth",
            model_path / "checkpoints" / f"model_{stage_name}_latest.pth",
            model_path / f"model_{stage_name}_best.pth",
            model_path / f"model_{stage_name}_latest.pth",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)

        checkpoints = sorted(model_path.glob("**/*.pth"), key=lambda item: item.stat().st_mtime, reverse=True)
        if checkpoints:
            return str(checkpoints[0])

    return str(model_path)


def write_best_summary(run_dir, lines):
    with open(Path(run_dir) / "best.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
