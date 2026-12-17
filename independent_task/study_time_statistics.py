"""
Study-time statistics mini-lab.
All observations are fictional and generated in this file; no external dataset is used.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)
vector_a = np.array([1, 2, 3], dtype=float)
vector_b = np.array([4, 5, 6], dtype=float)

def gradient_descent(rate, iterations=50, start=0.0):
    """Minimize f(w) = (w - 3)^2 using its derivative."""
    w = float(start)
    losses = []
    for _ in range(iterations + 1):
        losses.append((w - 3.0) ** 2)
        gradient = 2.0 * (w - 3.0)
        w -= rate * gradient
    return w, losses

def safe_correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def main():
    mean = float(np.mean(study_hours))
    median = float(np.median(study_hours))
    pop_var = float(np.var(study_hours, ddof=0))
    sample_var = float(np.var(study_hours, ddof=1))
    pop_std = float(np.std(study_hours, ddof=0))
    sample_std = float(np.std(study_hours, ddof=1))
    dot = float(np.dot(vector_a, vector_b))
    covariance = float(np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
    correlation = safe_correlation(study_hours, quiz_marks)

    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_comparison = {
        "normal_mean": mean,
        "outlier_mean": float(np.mean(outlier_hours)),
        "normal_median": median,
        "outlier_median": float(np.median(outlier_hours)),
        "normal_population_variance": pop_var,
        "outlier_population_variance": float(np.var(outlier_hours, ddof=0)),
    }

    constant_hours = np.full(8, 5.0)
    constant_correlation = safe_correlation(constant_hours, quiz_marks)

    gd = {}
    for rate in (0.01, 0.1, 0.5):
        final_w, losses = gradient_descent(rate)
        gd[str(rate)] = {"final_w": final_w, "initial_loss": losses[0],
                         "final_loss": losses[-1], "losses": losses}

    result = {
        "input": {"study_hours": study_hours.tolist(), "quiz_marks": quiz_marks.tolist(),
                  "vector_a": vector_a.tolist(), "vector_b": vector_b.tolist()},
        "statistics": {"mean": mean, "median": median,
                       "population_variance_ddof_0": pop_var,
                       "sample_variance_ddof_1": sample_var,
                       "population_standard_deviation": pop_std,
                       "sample_standard_deviation": sample_std,
                       "dot_product": dot, "sample_covariance": covariance,
                       "pearson_correlation": correlation},
        "outlier_comparison": outlier_comparison,
        "constant_vector_test": {"study_hours": constant_hours.tolist(),
                                 "correlation": constant_correlation,
                                 "explanation": "Undefined: a constant vector has zero standard deviation."},
        "gradient_descent": gd,
    }

    (OUTPUT_DIR / "results.json").write_text(json.dumps(result, indent=2))
    with (OUTPUT_DIR / "calculation_steps.txt").open("w") as f:
        f.write("Study-time statistics calculation steps\\n")
        f.write(f"Mean = sum(hours)/8 = {study_hours.sum():.2f}/8 = {mean:.4f}\\n")
        f.write(f"Median = average of sorted middle two values = {median:.4f}\\n")
        f.write(f"Population variance (ddof=0) = {pop_var:.4f}\\n")
        f.write(f"Sample variance (ddof=1) = {sample_var:.4f}\\n")
        f.write(f"Dot product = 1*4 + 2*5 + 3*6 = {dot:.4f}\\n")
        f.write(f"Sample covariance = {covariance:.4f}\\n")
        f.write(f"Pearson correlation = {correlation:.6f}\\n")
        f.write("First gradient step: w0=0, f'(w)=2(w-3)=-6; w1=w0-rate*(-6).\\n")
        for rate, values in gd.items():
            f.write(f"rate={rate}: initial loss={values['initial_loss']:.6f}, "
                    f"final loss={values['final_loss']:.6f}\\n")

    with (OUTPUT_DIR / "gradient_descent_losses.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "loss_rate_0.01", "loss_rate_0.1", "loss_rate_0.5"])
        for i in range(51):
            writer.writerow([i, gd["0.01"]["losses"][i], gd["0.1"]["losses"][i], gd["0.5"]["losses"][i]])

    plt.figure(figsize=(8, 5))
    for rate in ("0.01", "0.1", "0.5"):
        plt.plot(range(51), gd[rate]["losses"], label=f"learning rate {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Loss: (w - 3)^2")
    plt.title("Gradient descent loss by iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
    plt.close()

    print(json.dumps(result, indent=2))
    print(f"\\nSaved results to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
