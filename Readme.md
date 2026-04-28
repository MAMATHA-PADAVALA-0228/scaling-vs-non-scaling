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
🧠 What this means
x1 looks very important (big coefficient)
x2 looks almost ignored

👉 But that is misleading!

Because x2 is huge in value, small coefficient still matters.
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

##  WITH scaling (second experiment)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model2 = LinearRegression()
model2.fit(X_scaled, y)

print("With scaling:", model2.coef_)
Typical result:
With scaling: [1.98, 0.95]

🧠 What changed?

Now:

x1 ≈ 2 (close to true 2)
x2 ≈ 1 (close to true 0.001 effect after scaling adjustment)

👉 Model now correctly understands both features matter.

🔥 Key comparison

    ❌ Without scaling:
        [10.5, 0.0001]
        -> misleading importance
        -> dominated by scale differences
    
    
    ✅ With scaling:
        [1.98, 0.95]
        -> balanced learning
        -> correct relationship recovered

🧩 Why this happens (simple intuition)
     ❌ Without scaling:
        x2 is huge → model “gets confused”
        optimization gets biased
    ✅ With scaling:
        both features become “same size”
        model compares fairly

🎯 Visual intuition
    ❌  Before scaling:
        x1: 5-ish
        x2: 5000-ish  ← dominates everything
    ✅  After scaling:
        x1: -1 to 1
        x2: -1 to 1  ← equal importance


🧠 Final takeaway

👉 Scaling doesn’t change the real meaning of data
👉 It changes how the model perceives importance

