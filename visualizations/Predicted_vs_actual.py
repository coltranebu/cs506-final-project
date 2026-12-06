
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("preds.csv")

data = df[["gross_vacancy_rate", "predictions"]].dropna()

actual = data["gross_vacancy_rate"]
predicted = data["predictions"]

# Calculate correlation
correlation = actual.corr(predicted)

# Calculate MAE and RMSE
mae = (actual - predicted).abs().mean()
rmse = ((actual - predicted) ** 2).mean() ** 0.5

# Create scatterplot
plt.figure(figsize=(8, 6))

plt.scatter(actual, predicted, alpha=0.6)

# Perfect prediction reference line
minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Predictions"
)

plt.xlabel("Actual Gross Vacancy Rate (%)")
plt.ylabel("Predicted Gross Vacancy Rate (%)")

plt.title(
    f"Actual vs. Predicted Gross Vacancy Rates\n"
    f"Pearson r = {correlation:.3f}"
)

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("actual_vs_predicted.png", dpi=300)
plt.show()

print(f"Pearson correlation: {correlation:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
