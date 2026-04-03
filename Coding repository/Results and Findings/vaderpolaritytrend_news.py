import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Raed CSV
df = pd.read_csv("sentimental_csv/vaderbased_news.csv", parse_dates=["date"])

# Sort by date
df.sort_values(by="date", inplace=True)

# Group data by month 
# calculate the sum of polarity scores for each month
monthly_sentiment = df.resample('M', on='date')['polarity_score'].sum()
line_color = 'purple'

# Create Plot
plt.figure(figsize=(12, 6))

# Iterate through the monthly sentiment data
for i in range(len(monthly_sentiment) - 1):
    x = [monthly_sentiment.index[i], monthly_sentiment.index[i + 1]]
    y = [monthly_sentiment.iloc[i], monthly_sentiment.iloc[i + 1]]

    plt.plot(x, y, marker='o', linestyle='-', color=line_color, markersize=8)

# Find the month of  highest and lowest polarity scores
highest_month = monthly_sentiment.idxmax()
lowest_month = monthly_sentiment.idxmin()

# Mark the highest month 
plt.axvline(x=highest_month, color='green', linestyle='-.', linewidth=2, label=f'Highest Month: {highest_month.strftime("%b %Y")}')

# Mark the lowest month 
plt.axvline(x=lowest_month, color='red', linestyle='--', linewidth=2, label=f'Lowest Month: {lowest_month.strftime("%b %Y")}')

# Highlight the COVID-19 period
covid_start = pd.to_datetime("2020-03-11")
covid_end = pd.to_datetime("2023-05-05")
plt.axvspan(covid_start, covid_end, facecolor='red', alpha=0.3, label='COVID-19 Period')

plt.title("Polarity Score Trends Over Time (Monthly Sum)")
plt.xlabel("Date")
plt.ylabel("Sum of Polarity Scores")
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(rotation=45)
plt.gca().xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
plt.legend()

plt.tight_layout()
plt.show()
