import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

file_path = 'csv/Bitcoin_news.csv' 
df = pd.read_csv(file_path)

# Convert  to datetime 
df['date'] = pd.to_datetime(df['date'])
# calculate article length
df['article_length'] = df['heading'].apply(len)

# Get domain counts
domain_counts = df['domain'].value_counts()

# Get country counts
country_counts = df['sourcecountry'].value_counts()

# Summary Statistics
summary_stats = df['article_length'].describe()
plt.figure(figsize=(12, 6))
sns.histplot(df['article_length'], bins=20, kde=True)
plt.title('Histogram of Heading Lengths')
plt.xlabel('Heading Length (characters)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

# Plot for Domain Counts
plt.figure(figsize=(12, 6))
sns.barplot(x=domain_counts.head(20).index, y=domain_counts.head(20).values)
plt.title('Top 20 News Publications by Article Count')
plt.xlabel('Domain')
plt.ylabel('Number of Articles')
plt.xticks(rotation=45, ha='right')
plt.grid(True)
plt.show()

# Plot for Country Counts
plt.figure(figsize=(12, 6))
sns.barplot(x=country_counts.head(20).index, y=country_counts.head(20).values)
plt.title('Top 20 Countries by Number of News Articles')
plt.xlabel('Country')
plt.ylabel('Number of Articles')
plt.xticks(rotation=45, ha='right')
plt.grid(True)
plt.show()

print(summary_stats)
print("\nTop 5 News Publications:")
print(domain_counts.head(5))
print("\nTop 5 Countries:")
print(country_counts.head(5))
