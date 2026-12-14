# Polynomial Regression --- Complete Revision Notes

> **Dataset:** Kaggle King County House Sales (`kc_house_data.csv`)\
> **Feature (`X`):** `sqft_living`\
> **Target (`y`):** `price`\
> **Polynomial degree:** 2 (Quadratic)\
> **Train-test split:** 80:20, `random_state=42`\
> **Purpose:** Complete revision of the intuition, mathematics,
> NumPy-from-scratch implementation, Scikit-Learn workflow, evaluation,
> comparison, and interview concepts.

------------------------------------------------------------------------

## 1. What is Polynomial Regression?

Polynomial Regression is a regression technique used when the
relationship between an input feature and the target is **curved rather
than adequately represented by a straight line**.

Simple Linear Regression models the relationship as:

\[ `\hat `{=tex}y = b_0 + b_1x \]

Polynomial Regression extends this by adding powers of the input
feature:

\[ `\hat `{=tex}y = b_0 + b_1x + b_2x\^2 + b_3x\^3 + `\cdots `{=tex}+
b_nx\^n \]

For degree 2 (Quadratic Polynomial Regression):

\[ `\boxed{\hat y = b_0 + b_1x + b_2x^2}`{=tex} \]

In this project:

-   \(x\) = `sqft_living`
-   (x\^2) = square of `sqft_living`
-   (`\hat `{=tex}y) = predicted house price
-   (b_0) = intercept
-   (b_1) = coefficient of the linear feature
-   (b_2) = coefficient of the squared feature

### Key idea

Polynomial Regression does not replace Linear Regression with a
completely different fitting algorithm. It **creates additional
polynomial features** and then fits a linear model to those features.

The model is nonlinear with respect to the original input `x`, because
it can produce a curve. However, it is still linear with respect to the
coefficients (b_0,b_1,b_2).

------------------------------------------------------------------------

## 2. Linear vs Polynomial Regression

### Simple Linear Regression

\[ `\hat `{=tex}y = b_0 + b_1x \]

It fits a straight-line relationship.

### Polynomial Regression --- Degree 2

\[ `\hat `{=tex}y = b_0 + b_1x + b_2x\^2 \]

It can fit a curved relationship.

### What does the degree mean?

The degree tells us the highest power of the input feature included in
the model.

  Degree   Features (excluding the intercept/bias column)   Model
  -------- ------------------------------------------------ --------------------------
  1        \(x\)                                            (b_0+b_1x)
  2        (x,x\^2)                                         (b_0+b_1x+b_2x\^2)
  3        (x,x^2,x^3)                                      (b_0+b_1x+b_2x^2+b_3x^3)
  4        (x,x^2,x^3,x\^4)                                 Adds a fourth-power term

A higher degree gives the model more flexibility, but **more flexibility
does not automatically mean better test performance**.

------------------------------------------------------------------------

## 3. Understanding the Coefficients

For a degree-2 model:

\[ `\hat `{=tex}y=b_0+b_1x+b_2x\^2 \]

-   **(b_0) --- Intercept:** The model's predicted value when (x=0).
    This is a mathematical part of the equation; it may not have a
    practical interpretation for this house-price dataset.
-   **(b_1) --- Linear coefficient:** Controls the contribution of the
    original (x) feature.
-   **(b_2) --- Quadratic coefficient:** Controls the contribution of
    the squared feature and helps determine the curvature.

For the quadratic term:

-   If (b_2=0), the equation reduces to a straight line.
-   If (b_2\>0), the quadratic contribution curves upward.
-   If (b_2\<0), the quadratic contribution curves downward.

The size and sign of (b_2), together with the other terms and the input
range, determine the resulting curve. Do not interpret the sign alone as
a complete description of the model's behaviour.

------------------------------------------------------------------------

## 4. Dataset Understanding

We used the King County house-sales dataset.

  Item                                 Value
  ------------------------------------ ---------------
  Total rows                           21,613
  Total columns                        21
  Input feature                        `sqft_living`
  Target                               `price`
  `sqft_living` mean                   2,079.90
  `sqft_living` median                 1,910
  `sqft_living` minimum                290
  `sqft_living` maximum                13,540
  `price` mean                         540,088.14
  `price` median                       450,000
  `price` minimum                      75,000
  `price` maximum                      7,700,000
  Missing values in selected columns   None

### What did the scatter plot tell us?

We plotted `sqft_living` against `price`.

Observations:

-   In general, larger living areas tend to be associated with higher
    house prices.
-   The relationship showed a positive trend.
-   There were some very large houses and high prices.
-   A scatter plot alone does not prove that a quadratic model is better
    than a linear model.

**Important:** Unusual or extreme observations should not automatically
be deleted. They may represent genuine houses. We should investigate
them and make a decision based on context and the modelling objective.

### Scope of this project

The main objective was to learn and implement Polynomial Regression. We
therefore kept EDA focused on understanding the selected feature and
target instead of doing an extensive data-cleaning exercise.

------------------------------------------------------------------------

## 5. Train-Test Split

We split the data into training and testing sets:

-   80% training data
-   20% testing data
-   `random_state=42`

The resulting shapes were:

  Variable    Shape
  ----------- --------------
  `X_train`   `(17290, 1)`
  `X_test`    `(4323, 1)`
  `y_train`   `(17290,)`
  `y_test`    `(4323,)`

### Why split before fitting the model?

The model must learn from the training data and be evaluated on data it
did not train on.

This gives us a more realistic estimate of how the model performs on
unseen examples.

### Why is X two-dimensional?

Scikit-Learn expects feature data in a 2D structure:

\[ (`\text{number of samples}`{=tex},`\text{number of features}`{=tex})
\]

Here, we have one input feature, so `X_train` and `X_test` have one
column.

The target `y` is one-dimensional in this project.

------------------------------------------------------------------------

## 6. Polynomial Feature Creation

For degree 2, every input (x) is expanded into:

1.  \(1\) --- bias/intercept feature
2.  \(x\) --- original feature
3.  (x\^2) --- squared feature

Example:

If:

\[ x=\[2,3,4\] \]

Then the polynomial feature matrix including the bias column is:

\[ X\_{poly}=
```{=tex}
\begin{bmatrix}
1&2&4\\
1&3&9\\
1&4&16
\end{bmatrix}
```
\]

Each row represents one sample, and each column represents one feature.

### Why add a column of ones?

The column of ones allows the intercept (b_0) to be represented as part
of the matrix multiplication.

\[ X\_{poly}=
```{=tex}
\begin{bmatrix}
1&x_1&x_1^2\\
1&x_2&x_2^2\\
\vdots&\vdots&\vdots\\
1&x_n&x_n^2
\end{bmatrix}
```
\]

The coefficient vector is:

\[ `\theta`{=tex}=
```{=tex}
\begin{bmatrix}
b_0\\b_1\\b_2
\end{bmatrix}
```
\]

Predictions can then be written compactly as:

\[ `\hat `{=tex}y=X\_{poly}`\theta`{=tex} \]

### Why use `np.column_stack()`?

`np.column_stack()` combines one-dimensional arrays as columns.

For example, it can combine:

-   an array of ones,
-   the original `X_train` values,
-   the squared `X_train` values.

The arrays must have the same number of rows/samples.

------------------------------------------------------------------------

## 7. Polynomial Regression from Scratch --- NumPy

In this implementation, we calculate the coefficients using the **Normal
Equation** instead of using Scikit-Learn's `LinearRegression`.

### 7.1 Create the polynomial training matrix

``` python
import numpy as np

b0 = np.ones(X_train.shape[0])
b1 = X_train.flatten()
b2 = X_train.flatten() ** 2

X_train_poly = np.column_stack((b0, b1, b2))

print(X_train_poly.shape)
```

Expected output:

``` text
(17290, 3)
```

**Note:** `np.ones()` needs the number of rows/samples. The `flatten()`
operation makes the single feature a one-dimensional array so that it
can be combined as a column with `np.column_stack()`.

The resulting columns are:

  Column   Meaning
  -------- --------------------------
  1        Ones / intercept feature
  2        `sqft_living`
  3        `sqft_living ** 2`

### 7.2 Understand the Normal Equation

The Normal Equation calculates the least-squares coefficients directly:

\[ `\boxed{\theta=(X^TX)^{-1}X^Ty}`{=tex} \]

Where:

-   \(X\) = polynomial training feature matrix
-   (X\^T) = transpose of the feature matrix
-   \(y\) = actual training target values
-   (`\theta`{=tex}) = coefficient vector containing (b_0,b_1,b_2)
-   ((X^TX)^{-1}) = inverse of (X\^TX)

The goal is to find coefficients that minimise the sum of squared
training errors.

### 7.3 Calculate (X\^TX)

``` python
XTX = np.dot(X_train_poly.T, X_train_poly)
```

-   `.T` gives the transpose.
-   `np.dot()` performs matrix multiplication.
-   This is matrix multiplication, not element-wise multiplication.

Remember:

-   `A * B` → element-wise multiplication
-   `np.dot(A, B)` → dot product / matrix multiplication for these
    arrays

### 7.4 Calculate the inverse

``` python
XTX_inv = np.linalg.inv(XTX)
```

This calculates:

\[ (X^TX)^{-1} \]

### 7.5 Calculate (X\^Ty)

``` python
XTY = np.dot(X_train_poly.T, y_train)
```

This calculates:

\[ X\^Ty \]

### 7.6 Calculate the coefficients

``` python
theta = np.dot(XTX_inv, XTY)

print(theta)
```

Our result:

``` text
[2.64700357e+05 6.56456192e+00 5.06331499e-02]
```

Scientific notation converted into ordinary numbers:

  Coefficient     Approximate value
  ------------- -------------------
  (b_0)                  264700.357
  (b_1)                  6.56456192
  (b_2)                0.0506331499

Therefore, the fitted equation is approximately:

\[ `\boxed{\hat y=264700.357+6.56456192x+0.0506331499x^2}`{=tex} \]

### 7.7 Read the coefficients from `theta`

``` python
b0 = theta[0]
b1 = theta[1]
b2 = theta[2]
```

The coefficient vector is ordered to match the feature columns:

-   `theta[0]` → intercept coefficient
-   `theta[1]` → coefficient for (x)
-   `theta[2]` → coefficient for (x\^2)

------------------------------------------------------------------------

## 8. Create the Polynomial Test Matrix

The test data must have the **same feature transformation** as the
training data.

For every test sample, we need:

1.  A ones value
2.  The original `X_test` value
3.  The squared `X_test` value

``` python
b0_test = np.ones(X_test.shape[0])
b1_test = X_test.flatten()
b2_test = X_test.flatten() ** 2

X_test_poly = np.column_stack((b0_test, b1_test, b2_test))

print(X_test_poly.shape)
```

Expected output:

``` text
(4323, 3)
```

### Why must train and test features match?

The coefficient vector was learned using three columns:

\[ \[1,x,x\^2\] \]

Therefore, the test matrix must contain those same three columns in the
same order. Otherwise, the matrix multiplication would not represent the
same model.

------------------------------------------------------------------------

## 9. Generate Predictions

The prediction equation in matrix form is:

\[ `\boxed{\hat y=X_{test,poly}\theta}`{=tex} \]

Implementation:

``` python
y_pred = np.dot(X_test_poly, theta)

print(y_pred.shape)
```

Expected output:

``` text
(4323,)
```

This means the model generated one predicted price for each of the 4,323
test houses.

### Actual vs predicted values

-   `y_test` contains actual house prices.
-   `y_pred` contains model-predicted house prices.

We compare these two arrays to evaluate the model.

------------------------------------------------------------------------

## 10. Evaluation Metrics

We evaluated the model using:

1.  MAE --- Mean Absolute Error
2.  MSE --- Mean Squared Error
3.  R² --- R-squared score

### 10.1 MAE --- Mean Absolute Error

Formula:

\[ `\boxed{MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|}`{=tex} \]

In simple words:

**MAE tells us the average size of the prediction error.**

Why absolute value?

A prediction error can be positive or negative:

-   Actual = ₹50 lakh, predicted = ₹60 lakh → difference = -₹10 lakh
    (actual minus predicted).
-   Actual = ₹50 lakh, predicted = ₹40 lakh → difference = +₹10 lakh.

If we simply averaged signed errors, positive and negative values could
cancel each other. Absolute value makes every error non-negative so that
we measure its size.

NumPy implementation:

``` python
mae_diff = y_test - y_pred
mae_abs = np.abs(mae_diff)
mae = np.mean(mae_abs)

print(mae)
```

Result:

``` text
171786.30972476874
```

Interpretation:

The model's predictions are off by approximately **₹1.72 lakh on
average** on this test set.

Lower MAE is generally better when comparing models on the same target
and dataset.

### 10.2 MSE --- Mean Squared Error

Formula:

\[ `\boxed{MSE=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}`{=tex} \]

In simple words:

**MSE squares each prediction error and then calculates the average.**

Why square the errors?

-   Squaring makes negative and positive errors positive.
-   Larger errors receive much more weight because they are squared.

Example:

-   Error of 2 → squared error of 4
-   Error of 10 → squared error of 100

NumPy implementation:

``` python
mse_diff = (y_test - y_pred) ** 2
mse = np.mean(mse_diff)

print(mse)
```

Result:

``` text
82113931183.64458
```

MSE is expressed in squared target units, so its raw value is large and
less intuitive than MAE. It is especially useful for noticing models
that make some very large mistakes.

Lower MSE is generally better when comparing models on the same target
and dataset.

### 10.3 R² --- R-squared Score

Formula:

\[ `\boxed{R^2=1-\frac{SS_{res}}{SS_{total}}}`{=tex} \]

Where:

\[ SS\_{res}=`\sum`{=tex}(y_i-`\hat `{=tex}y_i)\^2 \]

\[ SS\_{total}=`\sum`{=tex}(y_i-`\bar `{=tex}y)\^2 \]

Definitions:

-   (SS\_{res}) = sum of squared differences between actual and
    predicted values.
-   (SS\_{total}) = sum of squared differences between actual values and
    the mean of actual values.
-   (`\bar `{=tex}y) = mean of the actual target values.

#### Step 1: Calculate SS_res

``` python
ss_res = np.sum((y_test - y_pred) ** 2)
```

This measures the total squared prediction error.

#### Step 2: Calculate the mean of actual test prices

``` python
y_test_mean = np.mean(y_test)
```

#### Step 3: Calculate SS_total

``` python
ss_tot = np.sum((y_test - y_test_mean) ** 2)
```

This measures how much the actual test prices vary around their mean.

#### Step 4: Calculate R²

``` python
r2_score = 1 - (ss_res / ss_tot)

print(r2_score)
```

Result:

``` text
0.4568347865369077
```

Interpretation:

The model explains approximately **45.68% of the variation in house
prices** in this test set.

**Important:** R² = 0.4568 does NOT mean the model is 45.68% accurate.
R² describes how much variation in the target is explained by the model
relative to predicting the mean as a baseline.

#### General interpretation of R²

-   (R\^2=1): perfect predictions on the evaluated data.
-   (R\^2=0): no improvement over predicting the target mean, under the
    standard R² definition.
-   (R\^2\<0): worse than the mean-prediction baseline on the evaluated
    data.

R² can be negative on test data. It is not restricted to the range 0 to
1.

------------------------------------------------------------------------

## 11. NumPy From Scratch --- Complete Code

The following is the consolidated version of the steps implemented
above. It assumes `X_train`, `X_test`, `y_train`, and `y_test` have
already been created using the same 80:20 split.

``` python
import numpy as np

# ---------------------------------
# 1. Create Polynomial Training Data
# ---------------------------------

b0 = np.ones(X_train.shape[0])
b1 = X_train.flatten()
b2 = X_train.flatten() ** 2

X_train_poly = np.column_stack((b0, b1, b2))


# ---------------------------------
# 2. Calculate Coefficients
#    Using Normal Equation
# ---------------------------------

XTX = np.dot(X_train_poly.T, X_train_poly)

XTX_inv = np.linalg.inv(XTX)

XTY = np.dot(X_train_poly.T, y_train)

theta = np.dot(XTX_inv, XTY)

print("Coefficients:", theta)


# ---------------------------------
# 3. Create Polynomial Test Data
# ---------------------------------

b0_test = np.ones(X_test.shape[0])
b1_test = X_test.flatten()
b2_test = X_test.flatten() ** 2

X_test_poly = np.column_stack((b0_test, b1_test, b2_test))


# ---------------------------------
# 4. Generate Predictions
# ---------------------------------

y_pred = np.dot(X_test_poly, theta)


# ---------------------------------
# 5. Calculate MAE
# ---------------------------------

mae_diff = y_test - y_pred
mae_abs = np.abs(mae_diff)
mae = np.mean(mae_abs)

print("MAE:", mae)


# ---------------------------------
# 6. Calculate MSE
# ---------------------------------

mse_diff = (y_test - y_pred) ** 2
mse = np.mean(mse_diff)

print("MSE:", mse)


# ---------------------------------
# 7. Calculate R²
# ---------------------------------

ss_res = np.sum((y_test - y_pred) ** 2)

y_test_mean = np.mean(y_test)

ss_tot = np.sum((y_test - y_test_mean) ** 2)

r2_score = 1 - (ss_res / ss_tot)

print("R2 Score:", r2_score)
```

### Numerical stability note

The Normal Equation written with an explicit matrix inverse is useful
for learning the mathematics. In practical numerical computing,
explicitly calculating an inverse can be less stable than solving the
least-squares problem directly.

A robust NumPy alternative is:

``` python
theta, residuals, rank, singular_values = np.linalg.lstsq(
    X_train_poly, y_train, rcond=None
)
```

This solves the least-squares problem without explicitly forming
((X^TX)^{-1}). The explicit Normal Equation above is retained in these
notes because it was the method used to learn the underlying
mathematics.

------------------------------------------------------------------------

## 12. Polynomial Regression Using Scikit-Learn

Scikit-Learn handles polynomial feature generation and coefficient
fitting through two components:

-   `PolynomialFeatures` --- creates polynomial features.
-   `LinearRegression` --- fits the linear model using those generated
    features.

### 12.1 Import required tools

``` python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

### 12.2 Split the data

``` python
X = df[["sqft_living"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

The split should be performed before fitting the polynomial transformer.

### 12.3 Create polynomial features

``` python
poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
```

Why use two different methods?

-   `fit_transform()` on training data learns the transformation setup
    and applies it.
-   `transform()` applies the already-established transformation to test
    data.

Do not fit a separate transformer on the test data. The test data must
receive the same feature transformation learned/applied for the training
workflow.

By default, `PolynomialFeatures(degree=2)` includes a bias column of
ones. `LinearRegression` also fits an intercept by default, so this can
create a redundant bias feature. Scikit-Learn handles the fitted model,
but a common clean approach is to use `include_bias=False` when the
estimator already fits an intercept.

### 12.4 Train the model

``` python
model = LinearRegression()

model.fit(X_train_poly, y_train)
```

-   `.fit()` trains the model using the transformed training features
    and actual training prices.
-   The model learns the coefficients.

### 12.5 Inspect coefficients

``` python
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)
```

Our approximate fitted values were:

``` text
Intercept: 264700.3569101111
Coefficients: [0.0, 6.56456192, 0.05063315]
```

The first coefficient is zero because the default polynomial transformer
includes a column of ones while `LinearRegression` separately fits an
intercept. The bias column is redundant.

The resulting equation is approximately:

\[ `\hat `{=tex}y=264700.36+6.56456x+0.05063315x\^2 \]

### 12.6 Generate predictions

``` python
y_pred = model.predict(X_test_poly)
```

`.predict()` uses the learned coefficients to predict prices for the
transformed test features.

### 12.7 Evaluate the model

``` python
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)
```

Results:

  Metric                Result
  -------- -------------------
  MAE               171,786.31
  MSE        82,113,931,183.64
  R²                    0.4568

------------------------------------------------------------------------

## 13. NumPy vs Scikit-Learn

  --------------------------------------------------------------------------------
  Stage                   NumPy From Scratch             Scikit-Learn
  ----------------------- ------------------------------ -------------------------
  Polynomial features     `np.ones()`, powers,           `PolynomialFeatures()`
                          `np.column_stack()`            

  Coefficients            Normal Equation                `LinearRegression()`

  Training                Matrix calculations            `.fit()`

  Prediction              `np.dot(X_test_poly, theta)`   `.predict()`

  MAE                     `np.mean(np.abs(...))`         `mean_absolute_error()`

  MSE                     `np.mean((...) ** 2)`          `mean_squared_error()`

  R²                      Manual SS_res / SS_total       `r2_score()`
                          formula                        
  --------------------------------------------------------------------------------

Both approaches produced almost identical coefficients, predictions, and
evaluation metrics.

**What does that tell us?**

It is strong evidence that our from-scratch implementation follows the
same least-squares fitting process and that the calculations were
implemented correctly for this dataset and split.

------------------------------------------------------------------------

## 14. Comparison with Simple Linear Regression

We compared Polynomial Regression with Simple Linear Regression using
the same train-test split and the same input feature (`sqft_living`).

  Metric     Simple Linear Regression   Polynomial Regression
  -------- -------------------------- -----------------------
  MAE                      177,867.54              171,786.31
  MSE               76,484,977,061.78       82,113,931,183.64
  R²                           0.4941                  0.4568

### What did we learn?

-   **MAE:** Polynomial Regression performed better because its average
    absolute error was lower.
-   **MSE:** Simple Linear Regression performed better because its mean
    squared error was lower.
-   **R²:** Simple Linear Regression performed better because it
    explained more of the variation in test prices.

### Final comparison conclusion

Polynomial Regression did not outperform Simple Linear Regression
overall in this experiment.

Adding (x\^2) gave the model more flexibility, but that extra
flexibility did not improve every test metric.

The correct model should be selected based on the evaluation objective
and performance on unseen data---not simply because it is more complex.

------------------------------------------------------------------------

## 15. Does Increasing the Degree Always Improve the Model?

**No. A higher degree does not automatically make a model better.**

For example:

-   Degree 2 includes (x) and (x\^2).
-   Degree 3 adds (x\^3).
-   Degree 10 includes powers up to (x\^{10}).

As the degree increases:

1.  The model can fit more complex curves.
2.  The model becomes more flexible.
3.  It may start fitting noise in the training data.
4.  It may perform worse on unseen test data.
5.  Higher powers can become extremely large depending on the scale of
    the input.

This can lead to **overfitting**: the model learns the training data too
closely but does not generalise well to new data.

### Our dataset observation

The input feature `sqft_living` contains large values. Squaring or
raising these values to higher powers can produce very large numbers.

This is one reason to be careful with high-degree polynomial features.
It is a plausible numerical and modelling concern, but it does not by
itself prove the exact reason for the metric differences in our
experiment.

### How should degree be selected?

-   Try reasonable degrees.
-   Compare training and validation performance.
-   Use cross-validation where appropriate.
-   Prefer a model that generalises well rather than one that simply
    fits training data closely.

------------------------------------------------------------------------

## 16. Common Mistakes and Important Reminders

### Mistake 1: Using element-wise multiplication instead of matrix multiplication

``` python
X_train_poly.T * X_train_poly
```

This performs element-wise multiplication when shapes allow it.

For matrix multiplication, use:

``` python
np.dot(X_train_poly.T, X_train_poly)
```

### Mistake 2: Passing arrays to `column_stack()` incorrectly

Incorrect:

``` python
np.column_stack(b0, b1, b2)
```

Correct:

``` python
np.column_stack((b0, b1, b2))
```

The arrays are passed together as a tuple (or list).

### Mistake 3: Using the wrong matrix in (X\^Ty)

Correct:

``` python
XTY = np.dot(X_train_poly.T, y_train)
```

Do not use `XTX` here. The formula specifically requires the transpose
of the original feature matrix multiplied by the target.

### Mistake 4: Squaring only the prediction array

Incorrect:

``` python
y_test - y_pred ** 2
```

Correct:

``` python
(y_test - y_pred) ** 2
```

Parentheses ensure that the difference is calculated first and then
squared.

### Mistake 5: Forgetting the test feature transformation

The model was trained with columns `[1, x, x²]`. The test data must be
transformed into the same columns in the same order before prediction.

### Mistake 6: Fitting the transformer separately on test data

Fit/transform the training data, then use the same fitted transformer to
transform test data.

### Mistake 7: Treating R² as prediction accuracy

R² = 0.4568 means approximately 45.68% of the variation in the test
target is explained by the model. It does not mean that 45.68% of
predictions are correct.

### Mistake 8: Assuming a higher degree is always better

A more complex model can overfit and perform worse on unseen data.

------------------------------------------------------------------------

## 17. Interview Questions and Answers

### Q1. What is Polynomial Regression?

Polynomial Regression is a regression technique that adds powers of
input features, such as (x\^2) or (x\^3), to model curved relationships
between inputs and the target.

### Q2. Why do we use Polynomial Regression?

We use it when a straight-line model is not flexible enough to represent
the relationship in the data and a curved relationship is more suitable.

### Q3. What is the equation for degree-2 Polynomial Regression?

\[ `\hat `{=tex}y=b_0+b_1x+b_2x\^2 \]

### Q4. What does the degree represent?

It represents the highest power of the input feature included in the
polynomial model.

### Q5. Is Polynomial Regression linear or nonlinear?

It is nonlinear with respect to the original input feature (x), but
linear with respect to the coefficients. It can therefore be fitted
using a linear regression estimator after polynomial features are
created.

### Q6. Why do we create polynomial features?

To give the model additional input columns such as (x\^2), allowing it
to represent curved patterns.

### Q7. Why do we add a column of ones?

It represents the intercept in the matrix form of the model.

### Q8. What is the Normal Equation?

It is a closed-form least-squares solution for the coefficients:

\[ `\theta`{=tex}=(X^TX)^{-1}X\^Ty \]

### Q9. What does MAE tell us?

It tells us the average absolute size of the model's prediction errors,
in the same unit as the target.

### Q10. What does MSE tell us?

It averages the squared prediction errors. Large errors have a stronger
impact because they are squared.

### Q11. What does R² tell us?

It tells us how much of the target's variation is explained by the model
compared with a mean-prediction baseline.

### Q12. Does a higher polynomial degree always improve performance?

No. It increases flexibility but can also cause overfitting and worse
performance on unseen data.

### Q13. Why must we transform test data in the same way as training data?

The model expects the same features, in the same order, that it was
trained on.

### Q14. Why did we use `fit_transform()` on training data and `transform()` on test data?

The transformation is established using training data. Test data must
only receive that same transformation; it must not independently fit a
new transformation.

### Q15. What did our experiment show?

Polynomial Regression had a lower MAE than Simple Linear Regression, but
Simple Linear Regression had better MSE and R² on the same test split.
Therefore, degree-2 Polynomial Regression did not provide an overall
improvement in this experiment.

------------------------------------------------------------------------

## 18. Quick Revision Cheat Sheet

  Concept                 Remember
  ----------------------- ----------------------------------------------------
  Polynomial Regression   Adds powers of input features
  Degree 2                (1,x,x\^2)
  Degree 2 equation       (`\hat `{=tex}y=b_0+b_1x+b_2x\^2)
  Bias column             Column of ones
  Combine columns         `np.column_stack((...))`
  Matrix multiplication   `np.dot(A, B)`
  Transpose               `X.T`
  Matrix inverse          `np.linalg.inv(X)`
  Normal Equation         ((X^TX)^{-1}X\^Ty)
  NumPy prediction        `np.dot(X_test_poly, theta)`
  MAE                     Average absolute error
  MSE                     Average squared error
  R²                      Variation explained relative to mean baseline
  Overfitting             Fits training data too closely; generalises poorly
  Higher degree           More flexibility, not guaranteed improvement

### Our final project results

  Item                                                    Result
  ------------------- ------------------------------------------
  Training samples                                        17,290
  Testing samples                                          4,323
  Polynomial degree                                            2
  Coefficients          `[264700.357, 6.56456192, 0.0506331499]`
  MAE                                                 171,786.31
  MSE                                          82,113,931,183.64
  R²                                                0.4568347865

------------------------------------------------------------------------

## 19. Final Takeaways

1.  Polynomial Regression helps represent curved relationships by adding
    polynomial features.
2.  Degree 2 adds (x\^2) to the original feature.
3.  The feature matrix for our model contains `[1, x, x²]`.
4.  We used the Normal Equation to calculate coefficients from scratch.
5.  We generated predictions by multiplying the test polynomial matrix
    by the coefficient vector.
6.  We implemented MAE, MSE, and R² manually using NumPy.
7.  We reproduced almost the same results with Scikit-Learn.
8.  In our experiment, Polynomial Regression did not beat Simple Linear
    Regression on every metric.
9.  A higher degree does not guarantee a better model.
10. Always evaluate model performance on unseen data.

**Polynomial Regression is complete: intuition, feature engineering,
Normal Equation, NumPy implementation, Scikit-Learn implementation,
prediction, evaluation, and model comparison.**
