# 🎓 Student Performance Prediction (Machine Learning Project)

## 📌 Project Overview

This project predicts **student final performance (G3)** using Machine Learning.
The model analyzes different factors like study time, school, family background, and past grades to predict the final marks.

This project demonstrates the **complete Machine Learning workflow**:

* Data preprocessing
* Encoding categorical variables
* Model training
* Model evaluation
* Data visualization

---

## 📂 Dataset

The dataset contains **student information and academic performance data**.

Example columns:

* school
* sex
* age
* address
* studytime
* failures
* activities
* internet
* G1 (First Period Grade)
* G2 (Second Period Grade)
* G3 (Final Grade → Target Variable)

Target variable:
**G3 – Final Grade**

---

## 🛠 Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Scikit-learn
* Jupyter Notebook

---

## ⚙️ Project Workflow

### 1️⃣ Import Libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```

### 2️⃣ Load Dataset

```python
df = pd.read_csv("student_data.csv")
```

### 3️⃣ Encode Categorical Columns

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])
```

### 4️⃣ Split Features and Target

```python
X = df.drop("G3", axis=1)
y = df["G3"]
```

### 5️⃣ Train Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 6️⃣ Train Model

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
```

### 7️⃣ Prediction

```python
predict_reg = model.predict(X_test)
```

---

## 📊 Model Visualization

### Actual vs Predicted Graph

```python
plt.scatter(y_test, predict_reg)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Performance")

plt.grid()
plt.show()
```

This graph shows how close the predicted values are to the actual values.

---

## 📈 Model Evaluation Metrics

The following metrics can be used to evaluate the model:

* Mean Squared Error (MSE)

Example:

```python
from sklearn.metrics import mean_squared_error
import numpy as np

mse = mean_squared_error(y_test, predict_reg)

## 📊 Results

The model predicts student final grades based on different academic and social factors.
The performance can be evaluated using MSE.

---

## 🚀 Future Improvements

* Feature selection
* Hyperparameter tuning
* Using advanced models (Random Forest, Gradient Boosting)
* Adding more datasets

---

## 👨‍💻 Author

**Rajnish Kumar Tiwari**

Machine Learning & Full Stack Developer

---
