
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
df = pd.read_csv("preds.csv")

# Calculate state-demeaned minimum wage
df["minimum_wage_state_demeaned"] = (
    df["minimum_wage"]
    - df.groupby("state")["minimum_wage"].transform("mean")
)

feature = "minimum_wage_state_demeaned"
target = "predictions"

data = df[[feature, target]].dropna()

x = data[feature]
y = data[target]

# Calculate Pearson correlation
correlation = x.corr(y)

# Create scatterplot
plt.figure(figsize=(8, 6))
plt.scatter(x, y, alpha=0.6)

# Add trendline
slope, intercept = np.polyfit(x, y, 1)
x_line = np.linspace(x.min(), x.max(), 100)
plt.plot(x_line, slope * x_line + intercept, linestyle="--")

plt.xlabel("State-Demeaned Minimum Wage ($)")
plt.ylabel("Predicted Gross Vacancy Rate (%)")
plt.title(
    f"State-Demeaned Minimum Wage vs. Predicted Vacancy Rate\n"
    f"Pearson r = {correlation:.3f}"
)

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("state_demeaned_minimum_wage_vs_predictions.png", dpi=300)
plt.show()

print(f"Pearson correlation: {correlation:.4f}")
