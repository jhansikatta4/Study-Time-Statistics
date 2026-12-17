# Study-time Statistics Mini-Lab

## Purpose and limitations
This mini-lab uses eight fictional pairs of daily study hours and quiz marks to practise descriptive statistics, vector operations, covariance/correlation, outlier analysis and gradient descent. It is a teaching sample, not a real learner record or a causal study. Correlation describes association only; it does not show that study time causes higher marks. Eight observations are too few to generalize to a wider student population.

## Data provenance
The eight study-hour values and paired quiz marks are synthetic values created for this assignment, based on the sample input suggested in the brief. No external dataset or personal student data is used.

## Input and method plan
- **Input:** `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`; paired `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`; dot-product vectors `[1, 2, 3]` and `[4, 5, 6]`.
- **Expected output:** mean, median, population/sample variance, standard deviations, dot product, sample covariance, Pearson correlation, outlier comparison, constant-vector handling, gradient-descent loss values and a loss plot.
- **Operation order:** load fixed inputs -> calculate summaries -> calculate vector/correlation measures -> test outlier and constant-vector cases -> run gradient descent -> save JSON, CSV, text calculations and plot.
- **Dependencies:** Python 3.10+; NumPy; Matplotlib. `unittest`, `csv`, `json` and `pathlib` are included with Python.

## Folder layout
- `walkthrough/walkthrough.py` — separate reproduction using the assignment's sample inputs.
- `independent_task/study_time_statistics.py` — complete independent implementation.
- `independent_task/outputs/` — generated results, calculation steps, loss CSV and plot.
- `tests/test_study_time.py` — numerical and boundary tests.
- `test_report.txt` — actual test execution record.

## Setup and execution
Run these commands from the `study-time-statistics` folder.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python walkthrough/walkthrough.py
python independent_task/study_time_statistics.py
python -m unittest discover -s tests -v
```

The main script creates `independent_task/outputs/results.json`, `calculation_steps.txt`, `gradient_descent_losses.csv` and `loss_vs_iteration.png`. The walkthrough prints its calculations to the terminal. Run the main script before opening generated outputs.

## Results and observations
The script records the actual numerical output in `independent_task/outputs/results.json`.
For this input, the mean is 2.8125, median is 2.75, population variance is 1.55859375,
sample variance is 1.78125, dot product is 32, sample covariance is approximately
21.30357 and Pearson correlation is approximately 0.994997. It uses `ddof=0` for population variance (divisor N) and `ddof=1` for sample variance (divisor N-1). The sample variance is larger because it uses the smaller denominator. Replacing 5.0 hours with 25.0 hours raises the mean and variance substantially, while the median changes much less. A constant study-hour vector has zero standard deviation, so Pearson correlation is undefined; the implementation returns `None` rather than dividing by zero.

Gradient descent minimizes `f(w) = (w - 3)^2` from `w=0`. The script compares learning rates 0.01 and 0.1 as required, and includes 0.5 as a third controlled comparison. All use the same starting value and 50 updates. The plot and CSV contain loss at every recorded iteration. A larger learning rate makes faster progress here, but learning rates that are too large can overshoot or diverge; the best rate depends on the objective function.

## Cross-checks
- Mean: sum of study hours is 22.5; `22.5 / 8 = 2.8125`.
- Population variance: `1.58984375` (NumPy `ddof=0`).
- First gradient update for rate 0.01: derivative at `w=0` is `-6`; updated `w=0.06`; loss after update is `(0.06-3)^2 = 8.6436`.

## Test report
`test_report.txt` records the final actual test-run results. During test development, two initially incorrect hand-entered variance expectations failed; they were recalculated from the input and corrected before the final run. The tests check exact numerical expectations within floating-point tolerance, constant-vector behavior and decreasing loss. Do not interpret a successful test run as evidence that the small synthetic dataset represents real students.
