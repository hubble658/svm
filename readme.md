# Wheat Variety Binary Classification using From-Scratch SVM

This repository contains a clean, modular implementation of **Support Vector Machines (SVM)** from scratch using only Python and NumPy. The project benchmarks Linear and Nonlinear SVM architectures on the UCI Seeds Dataset by transforming a multi-class problem into binary classification tasks (*belongs/does not belong*).

###  Key Implementations
* **Linear SVM (Primal Method):** Optimized from scratch using Stochastic Gradient Descent (SGD) with Hinge Loss.
* **Nonlinear SVM (Dual Formulation):** Implemented via Lagrangian Dual representation to support the **Kernel Trick**.
* **Custom Kernels:** Built-in dynamic support for both **Radial Basis Function (RBF)** and **Polynomial (Degree 3)** kernels without any external ML libraries.

---

###  Dataset & Preprocessing
The **UCI Seeds Data Set** contains 7 geometric features of wheat kernels belonging to 3 varieties: Kama (Class 1), Rosa (Class 2), and Canadian (Class 3).
* **Train/Test Split:** Handcrafted strict split using the first 25 belonging and 25 non-belonging records for training (50 total), and the subsequent 25+25 records for testing.
* **Normalization:** Applied Z-score standardization to eliminate geometric scale dominance.

---

###  Performance Results (Test Set Validation)

The models achieved exceptionally high accuracy across all target groups, proving that the dataset becomes highly linearly separable after normalization.

#### 1. Class 1 (Kama) vs All
* **Accuracy:** 96.00% | **F1-Score:** 0.9796
* **Confusion Matrix:** `[23 2] / [0 25]`

#### 2. Class 2 (Rosa) vs All
* **Accuracy:** 96.00% | **F1-Score:** 0.9615
* **Confusion Matrix:** `[25 0] / [2 23]`

#### 3. Class 3 (Canadian) vs All
* **Accuracy:** 98.00% | **F1-Score:** 0.9796
* **Confusion Matrix:** `[24 1] / [0 25]`

---

###  Decision Boundary Visualizations

To visualize the 7-dimensional feature space, the boundaries were projected onto a 2D subspace using Principal Component Analysis (PCA).

#### Target Classification Boundaries (Linear vs RBF)
Below are the decision boundaries generated when classifying a specific target wheat variety against the rest:

##### Class 1 vs All
![Class 1 Boundaries](images/class1_vs_all.png)

##### Class 2 vs All
![Class 2 Boundaries](images/class2_vs_all.png)

##### Class 3 vs All
![Class 3 Boundaries](images/class3_vs_all.png)

#### Architectural Comparison: Linear vs RBF vs Polynomial
The matrix below showcases how different kernel choices alter the geometric behavior of the decision hypersurface:
* **Linear:** Flat boundary.
* **RBF:** Localized exponential envelopes.
* **Polynomial (d=3):** Global cubic wave-like curvature.

![Kernel Comparison Matrix](images/kernel_comparison.png)

---

###  Key Takeaways & Conclusions
1. **Linear Dominance:** The Linear SVM performed identically to the RBF kernel on the test partition. Following **Occam's Razor**, the linear model is preferred due to its lower computational complexity and zero risk of overfitting.
2. **Geometric Divergence:** The RBF kernel handles constraints locally by creating protective bubbles around data clusters, whereas the Polynomial kernel warps the entire global vector space, requiring more iterations to reach stable convergence.

---

###  How to Run

Clone the repository and pipe the dataset into the desired script:

```bash
# Run Linear SVM Classification
python src/svm_linear.py < data/seeds_dataset.txt

# Run Nonlinear Kernel SVM Classification
python src/svm_nonlinear.py < data/seeds_dataset.txt

