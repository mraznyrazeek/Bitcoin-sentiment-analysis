import pandas as pd
import matplotlib.pyplot as plt

# Raed
bitcoin_news_df = pd.read_csv('csv/bitcoin_news.csv', parse_dates=['date'])

# Extract the columns
domain_column = bitcoin_news_df['domain']
country_column = bitcoin_news_df['sourcecountry']

# Get the count
top_10_domains = domain_column.value_counts().head(5)
top_5_countries = country_column.value_counts().head(5)

# Create a pie chart visualization for the top 10 domains
plt.figure(figsize=(12, 6))
plt.subplot(121)
plt.pie(top_10_domains, labels=top_10_domains.index, autopct='%1.1f%%', startangle=140)
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
plt.title('Top 10 Bitcoin News Domains')

# Create a pie chart visualization for the top 5 countries
plt.subplot(122)
plt.pie(top_5_countries, labels=top_5_countries.index, autopct='%1.1f%%', startangle=140)
plt.axis('equal') 
plt.title('Top 5 Bitcoin News Source Countries')
plt.tight_layout()

plt.show()
