# Basketball Shot-Quality Grading & Tactical Relocation Engine

An end-to-end machine learning and continuous optimization system built from scratch in **Python** and **NumPy** on real NBA shot logs. The project evaluates shot make probability from spatial and contextual game features and recommends higher-expected-value (xPts) shooting locations on the court.

## Overview

In modern basketball analytics, evaluating shot selection requires answering two connected questions:

1. **Shot Quality:** Given court coordinates, defender proximity, shot clock, and situational context, how likely is a shot to go in?
2. **Tactical Relocation:** If a player takes a low-value shot, where nearby on the court could they reposition to maximize expected points while respecting realistic movement constraints?

Rather than relying on high-level ML black boxes, this repository implements both the probabilistic classifier and the non-convex spatial optimizers directly in **NumPy** to highlight gradient dynamics, regularization, and local-optima behavior.

## Key Engineering Components

### 1. Shot-Quality Classifier (From Scratch in NumPy)

* **Model:** L2-Regularised Logistic Regression predicting shot make probability $P(\text{make} \mid \mathbf{x})$ and expected points $\text{xPts} = V_{\text{shot}} \cdot P(\text{make} \mid \mathbf{x})$ (accounting for 2-point vs. 3-point boundaries).
* **Optimization:** Trained via **Mini-Batch Gradient Descent with Momentum**, smoothing noisy mini-batch updates and accelerating convergence across correlated spatial and defender-distance features.
* **Validation:** Evaluated on held-out shot logs for probability calibration and discrimination across distinct court zones (restricted area, mid-range, corner three, and above-the-break three).

### 2. Tactical Court-Relocation Optimizer

* **Formulation:** Casts off-ball/on-ball repositioning as a constrained continuous optimization problem over court coordinates $(x, y)$, balancing expected-point gain against movement distance penalties and court boundaries.
* **Algorithms Compared:**
  * **Steepest-Ascent Hill Climbing:** Follows local objective gradients from the original shot coordinate; fast, but susceptible to getting trapped in local optima (e.g., settling just inside the 3-point arc instead of stepping out for higher expected value).
  * **Random-Restart Hill Climbing:** Launches multiple perturbed trajectories across feasible court regions to escape local optima and recover globally stronger shooting spots.

## Repository Structure

```text
nba-shot-quality-relocation/
├── README.md
├── model.py                  # From-scratch Regularised Logistic Regression + Momentum GD
├── optimizer.py              # Steepest-Ascent & Random-Restart Hill Climbing relocation engine
├── visualize.py              # Half-court expected-value heatmaps & relocation trajectory plots
└── figures/
    ├── court_ev_heatmap.png
    ├── relocation_paths.png
    └── training_convergence.png
```

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/nba-shot-quality-relocation.git
cd nba-shot-quality-relocation

# 2. Install dependencies
pip install numpy pandas matplotlib

# 3. Run training, relocation optimization, and figure generation
python visualize.py
```

## Visual Highlights

* **Half-Court Shot-Quality & Expected-Value Heatmap (`figures/court_ev_heatmap.png`):** Visualizes predicted make probability and expected points across court zones, highlighting the efficiency drop in deep mid-range areas versus the rim and 3-point arc.
* **Tactical Relocation Paths (`figures/relocation_paths.png`):** Compares single-start Steepest-Ascent trajectories against Random-Restart Hill Climbing paths, illustrating how multi-start search escapes local optima across the 3-point line.
* **Convergence Diagnostics (`figures/training_convergence.png`):** Tracks mini-batch loss decay under momentum alongside objective gain across hill-climbing iterations.

## Tech Stack

* **Core Computation:** Python, NumPy, Pandas
* **Visualization:** Matplotlib