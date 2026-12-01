# %% Imports

import matplotlib.pyplot as plt
import numpy as np
from pyod.models.deep_svdd import DeepSVDD
from pyod.models.ocsvm import OCSVM
from pyod.utils.data import generate_data
from pyod.utils.utility import standardizer
from scipy.io import loadmat
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


# %% Ex.1
def plot_results(
    X_train, y_train, y_train_pred, X_test, y_test, y_test_pred, model_name
):
    fig = plt.figure()
    fig.suptitle(f"{model_name}")

    datasets = [
        (X_train, y_train, "Train - Ground Truth"),
        (X_train, y_train_pred, "Train - Predicted"),
        (X_test, y_test, "Test - Ground Truth"),
        (X_test, y_test_pred, "Test - Predicted"),
    ]

    for i, (X, y, title) in enumerate(datasets, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        inliers = X[y == 0]
        outliers = X[y == 1]

        ax.scatter(
            inliers[:, 0], inliers[:, 1], inliers[:, 2], c="blue", label="Inliers"
        )
        ax.scatter(
            outliers[:, 0], outliers[:, 1], outliers[:, 2], c="red", label="Outliers"
        )
        ax.set_title(title)

    plt.tight_layout()
    plt.show()


def run(model, model_name, X_train, y_train, X_test, y_test):
    model.fit(X_train)

    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)
    y_test_scores = model.decision_function(X_test)

    ba = balanced_accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_scores)

    print(f"{model_name}:")
    print(f"Balanced Accuracy: {ba}")
    print(f"ROC AUC: {roc_auc}")

    plot_results(
        X_train, y_train, y_train_pred, X_test, y_test, y_test_pred, model_name
    )


contamination = 0.15
X_train, X_test, y_train, y_test = generate_data(  # pyright: ignore[reportAssignmentType]
    n_train=300, n_test=200, n_features=3, contamination=contamination
)

ocsvm_linear = OCSVM(kernel="linear", contamination=contamination)
run(ocsvm_linear, "OCSVM (Linear Kernel)", X_train, y_train, X_test, y_test)

ocsvm_rbf = OCSVM(kernel="rbf", contamination=contamination)
run(ocsvm_rbf, "OCSVM (RBF Kernel)", X_train, y_train, X_test, y_test)

deep_svdd = DeepSVDD(n_features=3, contamination=contamination, verbose=0)
run(deep_svdd, "DeepSVDD", X_train, y_train, X_test, y_test)


# %% Ex.2

data = loadmat("cardio.mat")
X = data["X"]
y = data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4)

y_train_sklearn = 1 - 2 * y_train  # pyright: ignore[reportOperatorIssue]
y_test_sklearn = 1 - 2 * y_test  # pyright: ignore[reportOperatorIssue]

contamination = np.mean(y_train == 1)

pipeline = Pipeline([("scaler", StandardScaler()), ("ocsvm", OneClassSVM())])

nu_values = [0.05, contamination, 0.15, 0.2, 0.3]
gamma_values = ["scale", "auto", 0.001, 0.01, 0.1, 1]

param_grid = [
    {
        "ocsvm__kernel": ["linear"],
        "ocsvm__nu": nu_values,
    },
    {
        "ocsvm__kernel": ["rbf", "poly", "sigmoid"],
        "ocsvm__gamma": gamma_values,
        "ocsvm__nu": nu_values,
    },
]

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
)

grid_search.fit(X_train, y_train_sklearn)

best_model = grid_search.best_estimator_
y_test_pred = best_model.predict(X_test)
test_ba = balanced_accuracy_score(y_test_sklearn, y_test_pred)

print(f"Best params:               {grid_search.best_params_}")
print(f"Best CV Balanced Accuracy: {grid_search.best_score_}")
print(f"Test Balanced Accuracy:    {test_ba}")


# %% Ex.3
data = loadmat("shuttle.mat")
X = data["X"]
y = data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4)

X_train, X_test = standardizer(X_train, X_test)  # pyright: ignore[reportAssignmentType]

n_features = X_train.shape[1]  # pyright: ignore[reportAttributeAccessIssue]
contamination = float(np.mean(y_train == 1))


def evaluate_model(model, name):
    model.fit(X_train)
    y_test_pred = model.predict(X_test)
    y_test_scores = model.decision_function(X_test)

    ba = balanced_accuracy_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_scores)
    print(f"{name} | BA: {ba} | ROC AUC: {roc_auc}")


ocsvm = OCSVM(contamination=contamination)
evaluate_model(ocsvm, "OCSVM (default RBF)")

deep_svdd_default = DeepSVDD(
    n_features=n_features,
    contamination=contamination,
    verbose=0,
)
evaluate_model(deep_svdd_default, "DeepSVDD (default [64, 32])")

architectures = [
    [16, 8],
    [32, 16],
    [128, 64, 32],
    [64, 32, 16, 8],
]

for arch in architectures:
    model = DeepSVDD(
        n_features=n_features,
        hidden_neurons=arch,
        contamination=contamination,
        verbose=0,
    )
    evaluate_model(model, f"DeepSVDD {arch}")
