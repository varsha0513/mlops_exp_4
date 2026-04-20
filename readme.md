✅ 1. Folder Structure
pfi-project/
│
└── app.py
✅ 2. Simple Code (app.py)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# Load dataset
X, y = load_iris(return_X_y=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Permutation Feature Importance
result = permutation_importance(model, X_test, y_test)

# Print importance
print("Feature Importance:", result.importances_mean)
✅ 3. Run the Code

Step 1: Open terminal

cd mlops_exp_4

Step 2: Run file

python app.py

✅ 4. Output Example

Feature Importance: [0.01 0.02 0.45 0.30]

✅ 5. Answers to Questions (VERY SHORT)
1. Features in dataset:
Sepal length
Sepal width
Petal length
Petal width
2. How PFI works:
Shuffle one feature
Check accuracy drop
More drop = more important
3. Process:
Train model
Shuffle each feature
Measure performance change
4. Result Analysis:
Highest value → most important feature
Usually: Petal length & Petal width
5. Evaluation:

Advantages:

Simple
Works with any model

Limitations:

Slow (repeats many times)
Affected by correlated features