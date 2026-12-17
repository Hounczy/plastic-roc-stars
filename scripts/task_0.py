import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from scripts.calculations import feature_selection
import matplotlib.pyplot as plt
from pathlib import Path


def generate_df(dataframe: pd.DataFrame):
    """
    Generates polynomial features for Task 0.
    """
    n = dataframe["speed_rpm"] / 1000
    Q = dataframe["flow_m3_h"]
    y = dataframe["power_w"]

    X = pd.DataFrame(index=dataframe.index)

    for i in range(4):
        for j in range(4):
            if i == 0 and j == 0:
                continue

            X[f"n{i}_Q{j}"] = (n**i) * (Q**j)

    return X, y


def evaluate(y_true, y_pred):
    errors = y_pred - y_true

    return {
        "RMSE": np.sqrt(np.mean(errors**2)),
        "MAE": np.mean(np.abs(errors)),
        "Mean Error": np.mean(errors)
    }


def main():

    # Load datasets
    df_train = pd.read_csv("data/case1/train1.csv")
    df_test = pd.read_csv("data/case1/test1.csv")

    X_train, y_train = generate_df(df_train)
    X_test, y_test = generate_df(df_test)

    # Feature selection
    model = LinearRegression()

    cros_val = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    features = list(X_train.columns)

    results = feature_selection(
        model, cros_val, X_train, features, y_train
    )

    best_result = results.loc[results["rmse"].idxmin()]
    selected_features = best_result["features"]

    print("\nBest result details:")
    print(best_result)

    # Train final model
    model.fit(X_train[selected_features], y_train)

    train_pred = model.predict(X_train[selected_features])
    test_pred = model.predict(X_test[selected_features])

    # Evaluate model
    final_results = pd.DataFrame([
        {
            "Dataset": "Training",
            **evaluate(y_train, train_pred)
        },
        {
            "Dataset": "Testing",
            **evaluate(y_test, test_pred)
        }
    ])

    print("\nFinal model performance:")
    print(final_results.round(4))

    # Extract regression parameters
    parameters = pd.DataFrame({
        "Feature": ["Intercept"] + selected_features,
        "Coefficient": [model.intercept_] + list(model.coef_)
    })

    print("\nRegression parameters:")
    print(parameters.to_string(index=False))

    # Recovered polynomial equation
    equation = f"P = {model.intercept_:.8g}"

    for feature, coefficient in zip(
        selected_features, model.coef_
    ):
        equation += f" {coefficient:+.8g} * {feature}"

    print("\nRecovered polynomial equation:")
    print(equation)

    # Create results directory
    results_dir = Path("results/task0")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save numerical results
    results.to_csv(
        results_dir / "feature_selection.csv", index=False
    )

    final_results.to_csv(
        results_dir / "final_results.csv", index=False
    )

    parameters.to_csv(
        results_dir / "regression_parameters.csv", index=False
    )

    # Flow versus prediction error
    errors = test_pred - y_test

    plt.figure(figsize=(10, 5))

    plt.scatter(
        df_test["flow_m3_h"],
        errors,
        alpha=0.6
    )

    plt.axhline(
        0,
        color="red",
        linestyle="--",
        label="Zero error"
    )

    plt.xlabel("Actual flow (m³/h)")
    plt.ylabel("Power prediction error (W)")
    plt.title("Task 0 – Flow vs. Prediction Error")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        results_dir / "flow_vs_error.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nResults saved to:", results_dir.resolve())

    plt.show()


if __name__ == "__main__":
    main()


print("Starting feature selection...")

results = feature_selection(
    model, cros_val, X_train, features, y_train
)

print("Feature selection completed!")