import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read CSV
bitcoin_data = pd.read_csv('csv/bitcoin_data.csv')
sentiment_data = pd.read_csv('sentimental_csv/bert_vader_based_News.csv')

# set Date as the index for  DataFrames
bitcoin_data['date'] = pd.to_datetime(bitcoin_data['date'])
bitcoin_data.set_index('date', inplace=True)
sentiment_data['date'] = pd.to_datetime(sentiment_data['date'])
sentiment_data.set_index('date', inplace=True)

# Define date ranges for both periods
pre_covid_start = '2017-01-01'
post_covid_start = '2020-01-01'

# Mapping of sentiment labels to numeric values
sentiment_mapping = {'Positive': 1, 'Neutral': 0, 'Negative': -1}

# Convert sentiment labels to numeric values
sentiment_data['sentiment_numeric'] = sentiment_data['bert_sentiment'].map(sentiment_mapping)
# sentiment_data['sentiment_numeric'] = sentiment_data['vader_sentiment'].map(sentiment_mapping)

# Define lag intervals
lag_intervals = [1, 7, 30, 60]

# Initialize lists to store lag values 
# Corresponding correlations for each era
lag_values_pre_covid = []
correlations_pre_covid = []
lag_values_post_covid = []
correlations_post_covid = []

# store results for each era
detailed_results_pre_covid = {}
detailed_results_post_covid = {}

# calculate correlations for each era
for lag in lag_intervals:
    sentiment_data_shifted = sentiment_data.copy()
    sentiment_data_shifted['sentiment_numeric'] = sentiment_data_shifted['sentiment_numeric'].shift(lag)
    # sentiment_data_shifted['sentiment_numeric'] = sentiment_data_shifted['vader_sentiment_numeric'].shift(lag)
    
    # Merge the shifted sentiment data 
    merged_data = pd.merge(bitcoin_data, sentiment_data_shifted, left_index=True, right_index=True, how='inner')
    
    # Filter data for the pre-COVID era
    pre_covid_data = merged_data[pre_covid_start:post_covid_start]
    
    # Filter data for the post-COVID era
    post_covid_data = merged_data[post_covid_start:]
    
    # Calculate the correlation 
    with pd.option_context('mode.use_inf_as_na', True):
        correlation_pre_covid = pre_covid_data['sentiment_numeric'].corr(pre_covid_data['Close'])
        correlation_post_covid = post_covid_data['sentiment_numeric'].corr(post_covid_data['Close'])
    
    # lag and correlation values to the appropriate lists for each era
    lag_values_pre_covid.append(lag)
    correlations_pre_covid.append(correlation_pre_covid)
    lag_values_post_covid.append(lag)
    correlations_post_covid.append(correlation_post_covid)
    
    # Store results 
    detailed_results_pre_covid[lag] = correlation_pre_covid
    detailed_results_post_covid[lag] = correlation_post_covid

# Set Seaborn style 
sns.set(style="whitegrid")

# Create plot
fig, axs = plt.subplots(1, 2, figsize=(18, 6))

# Plot for Pre-COVID era
sns.lineplot(x=lag_values_pre_covid, y=correlations_pre_covid, ax=axs[0], marker='o', color='b')
axs[0].set_xlabel('Lag (days)')
axs[0].set_ylabel('Correlation Coefficient')
axs[0].set_title('BERT News Sentiment vs. Bitcoin Price Correlation (Pre-COVID Era)')
axs[0].grid(True)

# Plot for Post-COVID era
sns.lineplot(x=lag_values_post_covid, y=correlations_post_covid, ax=axs[1], marker='o', color='r')
axs[1].set_xlabel('Lag (days)')
axs[1].set_ylabel('Correlation Coefficient')
axs[1].set_title('BERT News Sentiment vs. Bitcoin Price Correlation (Post-COVID Era)')
axs[1].grid(True)

plt.tight_layout()
plt.show()

# Print results
print("Detailed Results for Pre-COVID Era:")
for lag, correlation in detailed_results_pre_covid.items():
    print(f"Lag: {lag} days, Correlation: {correlation}")

print("\nDetailed Results for Post-COVID Era:")
for lag, correlation in detailed_results_post_covid.items():
    print(f"Lag: {lag} days, Correlation: {correlation}")
