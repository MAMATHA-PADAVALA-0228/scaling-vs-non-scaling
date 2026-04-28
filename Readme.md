# Effect of Not Scaling Features (Linear Regression)

## 📌 Goal

This project shows why **feature scaling matters** in machine learning.

---

## 🧠 Idea (Simple)

We create data using:

[
y = 2*x1 + 0.001*x2 + noise
]

* `x1` → small values (~5)
* `x2` → large values (~5000)

👉 Even though both affect `y`, their **scales are very different**

---

## ⚠️ Problem

Because:

* `x1` is small
* `x2` is large

👉 Model coefficients become hard to interpret
👉 Some ML algorithms may perform poorly without scaling

---

## 📦 Required Packages

* numpy
* scikit-learn

---

## ⚙️ Install Packages

Run this in terminal:

```bash
pip install numpy scikit-learn
```

---

## ▶️ How to Run

1. Save your code in a file, for example:

```
NonScaling.py
```

2. Run the file:

```bash
python NonScaling.py
```

---

## 🔍 Code Explanation

### 1. Import libraries

```python
import numpy as np
from sklearn.linear_model import LinearRegression
```
👉 We import:

NumPy → data creation
LinearRegression → model
StandardScaler → scaling tool
---

### 2. Generate data

```python
x1 = np.random.normal(5, 1, 100)
x2 = np.random.normal(5000, 1000, 100)
```

---

### 3. Create output

```python
y = 2*x1 + 0.001*x2 + np.random.normal(0, 0.5, 100)
```

---

### 4. Combine inputs

```python
X = np.column_stack((x1, x2))
```
This will convert the data in the below sample format
x1     x2
5      5000
4      4800
...
---

### 5. Train model

```python
model = LinearRegression()
model.fit(X, y)
```

---

### 6. Print coefficients

```python
print(model.coef_)
```

---

## 📊 Output

Example:

```
[2.01 0.00098]
```

---

## ❗ Key Point

👉 Even if output looks correct:

* Coefficients are not directly comparable
* Scale affects interpretation
* Some algorithms struggle without scaling

---

## ✅ Better Approach (Scaling)

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

## 💡 Final Takeaway

👉 Always check feature scale before training a model

---
