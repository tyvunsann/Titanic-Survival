# Titanic Survival Prediction

Predicting which passengers survived the Titanic using Python, pandas, and logistic regression, including a version of logistic regression I implemented from scratch with NumPy.

## Key Findings (EDA)

- **Sex** had the biggest impact: women survived at about 74% vs 19% for men (overall survival rate: 38%).
- **Class** mattered for everyone: 1st-class women survived at about 96%, while 1st-class men survived at about 36%, which is still nearly double the rate for men overall.
- **Age** mattered mostly for young children: passengers under 10 survived at about 59%, while ages 10–60 stayed near the 38% average and passengers over 60 dropped to 23%.
- **Fare:** survival rose from about 20% in the cheapest quarter to about 58% in the most expensive, but this mostly overlaps with class.

## Data Cleaning

- **Age** (177 missing): filled with the median age of each passenger's class, since 1st-class passengers tended to be older.
- **Embarked** (2 missing): filled with the most common port.
- **Cabin** (mostly missing): converted into a `HasCabin` feature (1 or 0) instead of filling it.
- **Sex**: encoded as male = 1, female = 0.
- **FamilySize**: created from `SibSp` + `Parch`.
- **Fare** (1 missing in test.csv only): filled with the training set's median.

## Model

**Features used:** Sex, Pclass, Age, Fare, FamilySize (scaled with `StandardScaler`).

I implemented logistic regression from scratch: `sigmoid`, `compute_cost_logistic`, `compute_gradient_logistic`, and `gradient_descent`. Then I compared it to scikit-learn's `LogisticRegression`.

| Feature | My weights | scikit-learn |
|---------|------------|--------------|
| Sex     | −1.32      | −1.31        |
| Pclass  | −0.98      | −0.97        |
| Age     | −0.57      | −0.56        |
| FamilySize | −0.33   | −0.32        |
| Fare    | +0.14      | +0.14        |

Both models learned nearly identical weights. Sex and class had the strongest effect, which matches the EDA. Gradient descent converged from a cost of 0.68 to about 0.44 over 1,000 iterations (learning curve in the notebook).

## Results

| Data | Accuracy |
|------|----------|
| Training set | 79.9% |
| Validation set (20% held out) | 80.4% (both models) |
| **Kaggle test set** | **76%** |

## What I Learned

- When debugging my own logistic regression model, I found out that when computing the partial derivative dj_db, I forgot to subtract y[i] inside of the outer loop and it kept causing errors to my code. The weights also kept blowing up and the N/A values pointed me to the error.
- Data leakage: I fit the scaler only on training data because the data the is supposed to be brand new, like the model hasn't seen it before. Fitting is only for training data, and it means it learns anything. When we're applying what is learned we flat out use predict or transform.
- Training and predicting: `fit` only needs X and y, while `transform/predict` only need X, because the objects store what they learn.
- I expected that being younger = higher chance of survival, but smaller age groups showed that only children under 10 really stood out.

## What I'd Try Next

- Add `IsAlone` or family size buckets, since family size had an up-then-down pattern that a single weight can't capture
- Include `HasCabin` and the Embarked features and compare
- Try tree-based models like random forests

## How to Run

1. Download `train.csv` and `test.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data)
2. `pip install pandas numpy matplotlib scikit-learn jupyter`
3. Open `titanic.ipynb` and run all cells