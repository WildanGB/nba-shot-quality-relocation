# NBA Shot Selection & Spatial Value Analysis

A data-driven machine learning and spatial optimisation project evaluating shot quality and shot-location efficiency in professional basketball.

---

## Overview

In modern basketball analytics, evaluating a player's shot selection goes beyond raw field goal percentage. A shot's true value depends on both the **probability of making the shot** ($p_{\text{make}}$) and its **point value** (2 vs. 3 points), yielding an **Expected Points (EP)** metric:

$$
\text{EP} = p_{\text{make}} \times \text{Shot Value}
$$

This project builds a baseline logistic regression shot-probability model from scratch using historical shot-tracking coordinates and contextual features, then uses spatial hill-climbing optimisation to identify higher-value floor locations for missed shots while enforcing realistic court-spacing constraints.

---

## Features & Methodology

* **Exploratory & Spatial Data Pipeline:** Parses shot coordinates (`LOC_X`, `LOC_Y`), shot distances, shot types (2PT vs. 3PT), and game context (`PERIOD`, `MINUTES_REMAINING`, `SECONDS_REMAINING`, `SHOT_TYPE`) across historical NBA shot logs.
* **Custom Logistic Regression Model:** Implements binary cross-entropy loss, gradient descent, and L2 regularisation from scratch in NumPy—alongside a baseline linear classifier and a random-restart warm-start solver—to estimate make probabilities ($p_{\text{make}}$) on unseen test games.
* **Spatial Shot-Relocation Optimiser:** Uses greedy hill-climbing search across court coordinates to evaluate whether missed shots could have achieved higher Expected Points ($\text{EP}$) from nearby legal positions on the floor.
* **Sensitivity & Constraint Guardrails:** Evaluates model robustness under varying regularisation strengths ($\lambda$) and applies spacing/distance constraints so recommended shot relocations remain physically realistic.

---

## Project Structure & Notebook Contents

The main analysis is contained in the Jupyter Notebook (`shot_quality_relocation.ipynb`), structured into the following sections:

1. **Data Loading & Preprocessing:** Cleans shot coordinates, extracts contextual features, and splits data chronologically into training and unseen test sets to prevent data leakage.
2. **Model Implementation:** Houses the NumPy-based logistic regression classifier, linear baseline, evaluation metrics (Accuracy, Precision, Recall, F1-Score, Log-Loss), and the spatial hill-climbing relocation algorithm.
3. **Experiments & Evaluation:**
   * *Experiment 1:* Compares convergence and classification performance across the linear baseline, standard logistic regression, and random-restart warm-start logistic regression on unseen test shots.
   * *Experiment 2:* Evaluates Expected Points ($\text{EP}$) gains and relocation behaviour under varying spatial constraints and regularisation settings.
4. **Visualisations:**
   * **Figure 1 (`convergence_and_calibration.png`):** Training loss convergence curves and probability calibration / performance comparison across models.
   * **Figure 2 (`shot_relocation_court_map.png`):** Half-court spatial plot illustrating original missed shot locations versus their optimised higher-EP target coordinates.

---

## Requirements & Setup

To run the notebook locally, ensure you have Python 3.8+ and the following standard scientific libraries installed:

```bash
pip install numpy pandas matplotlib jupyter
```

### Running the Analysis

1. Clone this repository and navigate to the project directory.
2. Place the shot log dataset (`nba_shots.csv` or equivalent shot coordinate dataset) in the `data/` directory.
3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook shot_quality_relocation.ipynb
   ```
4. Run all cells sequentially to reproduce the model training, evaluation tables, and the two court/convergence figures.
