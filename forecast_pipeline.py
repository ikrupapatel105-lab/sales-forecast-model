import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

def mape(a, f):
    return np.mean(np.abs((a - f) / a)) * 100

def rmse(a, f):
    return np.sqrt(np.mean((a - f) ** 2))

def run_pipeline(path="monthly_sales.csv", test_months=6, horizon=6):
    sales = pd.read_csv(path, index_col=0, parse_dates=True)["sales"].asfreq("MS")
    train, test = sales.iloc[:-test_months], sales.iloc[-test_months:]
    baseline = sales.shift(12).iloc[-test_months:]

    model = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
    pred = model.forecast(test_months)

    lines = [
        "Data up to: %s" % sales.index[-1].strftime("%Y-%m"),
        "Baseline     MAPE %.2f%%  RMSE %.2f" % (mape(test, baseline), rmse(test, baseline)),
        "Holt-Winters MAPE %.2f%%  RMSE %.2f" % (mape(test, pred), rmse(test, pred)),
    ]

    final = ExponentialSmoothing(sales, trend="add", seasonal="add", seasonal_periods=12).fit()
    future = final.forecast(horizon)
    future.to_csv("forecast.csv", header=["forecast"])

    plt.plot(sales, label="History")
    plt.plot(future, label="Forecast")
    plt.legend()
    plt.title("Sales forecast, next %d months" % horizon)
    plt.savefig("forecast_chart.png")

    open("metrics.txt", "w").write("\n".join(lines))
    print("\n".join(lines))
    print("Saved forecast.csv, forecast_chart.png, metrics.txt")

if __name__ == "__main__":
    run_pipeline()