import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Raed and Load csv
file_path = 'csv/bitcoin_data.csv'
bitcoin_data = pd.read_csv(file_path)

#target column names
date_column = 'date'
price_column = 'Close'

# Convert to datetime ans set date column to index
bitcoin_data[date_column] = pd.to_datetime(bitcoin_data[date_column])
bitcoin_data.set_index(date_column, inplace=True)

# Define the start and end dates
covid_start_date = pd.to_datetime('2020-03-01')
covid_end_date = pd.to_datetime('2021-12-31')

# Split the data into oeriods
pre_covid_data = bitcoin_data[bitcoin_data.index < covid_start_date]
during_covid_data = bitcoin_data[(bitcoin_data.index >= covid_start_date) & (bitcoin_data.index <= covid_end_date)]
post_covid_data = bitcoin_data[bitcoin_data.index > covid_end_date]

# Calculate the average values 
pre_covid_avg = pre_covid_data[price_column].mean()
during_covid_avg = during_covid_data[price_column].mean()
post_covid_avg = post_covid_data[price_column].mean()

# Create visulization
fig, ax = plt.subplots(figsize=(14, 8))

# Plot the Bitcoin price trend
sns.lineplot(data=pre_covid_data, x=pre_covid_data.index, y=price_column, ax=ax, label='Pre-COVID', color='green')
sns.lineplot(data=during_covid_data, x=during_covid_data.index, y=price_column, ax=ax, label='During COVID', color='red')
sns.lineplot(data=post_covid_data, x=post_covid_data.index, y=price_column, ax=ax, label='Post-COVID', color='blue')

# Add horizontal bars
ax.axhline(y=pre_covid_avg, color='green', linestyle='--', label=f'Avg Pre-COVID: {pre_covid_avg:.2f}', alpha=0.7)
ax.axhline(y=during_covid_avg, color='red', linestyle='--', label=f'Avg During COVID: {during_covid_avg:.2f}', alpha=0.7)
ax.axhline(y=post_covid_avg, color='blue', linestyle='--', label=f'Avg Post-COVID: {post_covid_avg:.2f}', alpha=0.7)
ax.grid(True, linestyle='--', alpha=0.6)
ax.set_xlabel('Date', fontsize=14)
ax.set_ylabel('Close Price (USD)', fontsize=14)

# Tittle for visual 
ax.set_title('Bitcoin Price Trend (Pre-COVID, During COVID, Post-COVID) with Average Trends', fontsize=16)
ax.legend(loc='best', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
