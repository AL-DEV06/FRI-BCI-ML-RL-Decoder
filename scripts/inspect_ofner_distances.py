"""Plot training-state covariance geometry for the saved Ofner tangent models."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import mean_riemann
from threadpoolctl import threadpool_limits


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe(covariances, labels):
    if not np.isfinite(covariances).all() or np.min(np.linalg.eigvalsh(covariances)) <= 0:
        raise ValueError("Require finite positive-definite covariance matrices.")
    centers = np.stack([mean_riemann(covariances[labels == label], tol=1e-8, maxiter=100)
                        for label in range(3)])
    matrix = np.array([[float(distance_riemann(a, b)) for b in centers] for a in centers])
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-7)
    np.testing.assert_allclose(matrix.diagonal(), 0, atol=1e-7)
    radii = [np.asarray(distance_riemann(covariances[labels == label], centers[label])).ravel()
             for label in range(3)]
    return {"center_distances": matrix.tolist(), "counts": [len(r) for r in radii],
            "median_distance_to_own_center": [float(np.median(r)) for r in radii],
            "distance_to_own_center": [r.tolist() for r in radii]}


def run(source, output):
    protocol = read_json(source / "protocol.json")
    config = protocol["config"]
    output.mkdir(parents=True, exist_ok=False)
    data, provenance = {}, {}
    for subject in config["subjects"]:
        folder = source / f"subject_{subject:03d}"
        checkpoint = read_json(folder / "prepared.json")
        for filename, key in (("windows.npz", "windows_sha256"), ("metadata.json", "metadata_sha256")):
            digest = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
            if digest != checkpoint[key]:
                raise ValueError("Prepared inputs changed since model fitting.")
            provenance[str(folder / filename)] = digest
        records = read_json(folder / "metadata.json")
        data[subject] = {}
        with np.load(folder / "windows.npz", allow_pickle=False) as arrays:
            for arm in ("causal", "cleaned"):
                indices = np.arange(len(records)) if arm == "causal" else arrays["kept_indices"]
                selected = [records[i] for i in indices]
                training = np.array([i for i, r in enumerate(selected) if r["run"] in config["training_runs"]])
                data[subject][arm] = {"X": arrays[arm][training],
                                      "records": [selected[i] for i in training]}
    results = {}
    for subject in [None, *config["subjects"]]:
        scope = "pooled" if subject is None else f"subject_{subject:03d}"
        subjects = config["subjects"] if subject is None else [subject]
        results[scope] = {}
        for arm in ("causal", "cleaned"):
            folder = source / scope / f"tangent_{arm}"
            artifact = joblib.load(folder / "model.joblib")
            records = [r for s in subjects for r in data[s][arm]["records"]]
            if [r["trial_id"] for r in records] != read_json(folder / "training_trial_ids.json"):
                raise ValueError("Analysis trials differ from saved model training trials.")
            X = np.concatenate([data[s][arm]["X"] for s in subjects])
            covariance = artifact["model"].named_steps["covariance"].transform(X)
            labels = np.array([r["label_id"] for r in records])
            results[scope][arm] = describe(covariance, labels)
            results[scope][arm]["training_trial_ids"] = [r["trial_id"] for r in records]

    payload = {"states": config["class_names"], "metric": "affine-invariant Riemannian distance",
               "covariance_estimator": "saved model's OAS covariance transform",
               "centers": "Riemannian mean of each class's training covariances",
               "runs_used": config["training_runs"], "input_sha256": provenance, "results": results}
    (output / "distances.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draw(results, output)
    lines = ["# Ofner training-state Riemannian distances", "",
             "States are REST, HAND_OPEN and HAND_CLOSE. Only training runs 1-8 are used. Each center is the Riemannian mean of the saved model's OAS trial covariance matrices. Distances are dimensionless affine-invariant geodesic distances.", "",
             "| Model scope | Processing | Rest–open | Rest–close | Open–close | Median trial distance to its own center (rest / open / close) |",
             "|---|---|---:|---:|---:|---|"]
    for scope, arms in results.items():
        for arm, result in arms.items():
            matrix = np.array(result["center_distances"])
            spread = " / ".join(f"{v:.3f}" for v in result["median_distance_to_own_center"])
            lines.append(f"| {scope} | {arm} | {matrix[0,1]:.3f} | {matrix[0,2]:.3f} | {matrix[1,2]:.3f} | {spread} |")
    lines += ["", "These are descriptive distances between class covariance centers. The fitted decoder uses tangent-space LDA with a common training reference and learned discriminant directions. Center distances alone do not determine classifier accuracy or provide a universal separation threshold. Pooled variability includes differences between people. Cleaner comparisons also include filtering and referencing changes.", "",
              "Definition: https://pyriemann.readthedocs.io/en/v0.12/generated/pyriemann.geometry.distance.distance_riemann.html"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))


def draw(results, output):
    names = ["REST", "OPEN", "CLOSE"]
    vmax = max(np.max(arms[arm]["center_distances"]) for arms in results.values() for arm in arms)
    radius_max = max(max(max(values) for values in result["distance_to_own_center"])
                     for result in results["pooled"].values())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for row, arm in enumerate(("causal", "cleaned")):
        result = results["pooled"][arm]
        matrix = np.array(result["center_distances"])
        ax = axes[row, 0]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center",
                        color="white" if matrix[i,j] > vmax / 2 else "black")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
               title=f"{arm.capitalize()}: distance between state centers")
        ax = axes[row, 1]
        ax.boxplot(result["distance_to_own_center"], tick_labels=names, showfliers=True,
                   flierprops={"markersize": 2, "alpha": .35})
        for i, value in enumerate(result["median_distance_to_own_center"], 1):
            ax.text(i, .97, f"median {value:.3f}", ha="center", va="top", transform=ax.get_xaxis_transform())
        ax.set(ylabel="Riemannian distance to own state center", ylim=(0, radius_max * 1.12),
               title="Within-state variation across training trials")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Ofner2017 · Pooled covariance geometry · training runs 1–8\n240 windows per state · OAS covariances · dimensionless distances", fontsize=12)
    fig.savefig(output / "pooled_distances.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), constrained_layout=True)
    for column, subject in enumerate(range(1, 6)):
        for row, arm in enumerate(("causal", "cleaned")):
            matrix = np.array(results[f"subject_{subject:03d}"][arm]["center_distances"])
            ax = axes[row, column]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                            color="white" if matrix[i,j] > vmax / 2 else "black")
            ax.set(xticks=range(3), yticks=range(3), xticklabels=names, yticklabels=names,
                   title=f"S{subject:02d} · {arm}")
    fig.suptitle("Individual training-state centers · shared color scale", fontsize=13)
    fig.savefig(output / "participant_distances.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/ofner2017_initial"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ofner2017_distances"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.source, args.output)
