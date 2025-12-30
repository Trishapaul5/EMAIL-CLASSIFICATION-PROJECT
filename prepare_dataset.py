import pandas as pd

# Read the tab-separated file
df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['v1', 'v2'])

# Add extra columns to match expected format
df['Unnamed: 2'] = None
df['Unnamed: 3'] = None
df['Unnamed: 4'] = None

# Save as CSV
df.to_csv('spam.csv', index=False)
print("✓ Dataset prepared as spam.csv")