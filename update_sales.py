import numpy as np
import pandas as pd

s = pd.read_csv("monthly_sales.csv", index_col=0, parse_dates=True)["sales"]
next_month = s.index[-1] + pd.offsets.MonthBegin(1)
s.loc[next_month] = s.iloc[-12] + (s.iloc[-1] - s.iloc[-13]) + np.random.normal(0, 5)
s.to_csv("monthly_sales.csv", header=["sales"])
print("Added", next_month.strftime("%Y-%m"))