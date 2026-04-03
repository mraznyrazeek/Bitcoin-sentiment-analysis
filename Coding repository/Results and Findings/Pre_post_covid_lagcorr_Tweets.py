import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read CSV
bitcoin_data = pd.read_csv('csv/bitcoin_data.csv')
sentiment_data = pd.read_csv('sentimental_csv/bert_vader_based_Tweets.csv')

# Set date as the index for both DataFrames
bitcoin_data['date'] = pd.to_datetime(bitcoin_data['date'])
bitcoin_data.set_index('date', inplace=True)
sentiment_data['date'] = pd.to_datetime(sentiment_data['date'])
sentiment_data.set_index('date', inplace=True)

# Define the start date for the post-COVID era
post_covid_start = '2021-02-05'

# Mapping of sentiment labels to numeric values
sentiment_mapping = {'Positive': 1, 'Neutral': 0, 'Negative': -1}

# Convert sentiment labels to numeric values
sentiment_data['sentiment_numeric'] = sentiment_data['vader_sentiment'].map(sentiment_mapping)

# Define lag intervals 
lag_intervals = [1, 7, 30, 60]

# Initialize lists to store lag values
# Corresponding correlations for the post-COVID era
lag_values_post_covid = []
correlations_post_covid = []

# Store results for the post-COVID era
detailed_results_post_covid = {}

# Iterate through each lag interval and calculate correlations 
for lag in lag_intervals:
    sentiment_data_shifted = sentiment_data.copy()
    sentiment_data_shifted['sentiment_numeric'] = sentiment_data_shifted['sentiment_numeric'].shift(lag)
    
    # Merge the shifted sentiment data 
    merged_data = pd.merge(bitcoin_data, sentiment_data_shifted, left_index=True, right_index=True, how='inner')
    
    # Filter data for the post-COVID era
    post_covid_data = merged_data[post_covid_start:]
    
    # Calculate the correlation
    with pd.option_context('mode.use_inf_as_na', True):
        correlation_post_covid = post_covid_data['sentiment_numeric'].corr(post_covid_data['Close'])
    
    # lag and correlation values to the  lists for the post-COVID era
    lag_values_post_covid.append(lag)
    correlations_post_covid.append(correlation_post_covid)
    
    # Store  results 
    detailed_results_post_covid[lag] = correlation_post_covid

# Set Seaborn style 
sns.set(style="whitegrid")

# Create a plot for the post-COVID era
plt.figure(figsize=(10, 6))
sns.lineplot(x=lag_values_post_covid, y=correlations_post_covid, marker='o', color='b')
plt.xlabel('Lag (days)')
plt.ylabel('Correlation Coefficient')
plt.title('VADER Tweets Sentiment vs. Bitcoin Price Correlation (Post-COVID Era)')
plt.grid(True)

# Show plot
plt.tight_layout()
plt.show()

# Print results 
print("Results for Post-COVID Era sentiments on Tweets:")
for lag, correlation in detailed_results_post_covid.items():
    print(f"Lag: {lag} days, Correlation: {correlation}")
