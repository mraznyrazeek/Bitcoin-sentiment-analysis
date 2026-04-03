import pandas as pd
import matplotlib.pyplot as plt

# Read CSV
bitcoin_news_df = pd.read_csv('csv/bitcoin_news.csv', parse_dates=['date'])

# Extract the columns
domain_column = bitcoin_news_df['domain']
country_column = bitcoin_news_df['sourcecountry']

# Count domain and country occupency
top_10_domains = domain_column.value_counts().head(30)

# Create a bar chart 
plt.figure(figsize=(12, 6))
plt.barh(range(len(top_10_domains)), top_10_domains.values, tick_label=top_10_domains.index, color='skyblue')
plt.xlabel('Count')
plt.ylabel('Domain')
plt.title('Top 30 Bitcoin News Domains and Their Respective Countries')

# Add country information 
for i, domain in enumerate(top_10_domains.index):
    country = bitcoin_news_df[bitcoin_news_df['domain'] == domain]['sourcecountry'].iloc[0]
    plt.text(top_10_domains.values[i], i, f'{country}', va='center', fontsize=10)

plt.gca().invert_yaxis() 
plt.tight_layout()
plt.show()