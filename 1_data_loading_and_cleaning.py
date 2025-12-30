"""
SMS SPAM CLASSIFIER - PART 1: DATA LOADING AND CLEANING
========================================================

INTERVIEW EXPLANATION:
----------------------
This script handles the initial data preparation phase.
Key concepts: Data loading, handling missing values, encoding labels, removing duplicates

WHY EACH STEP MATTERS:
- Data cleaning ensures model quality (garbage in = garbage out)
- Label encoding converts text labels to numbers (ML models need numbers)
- Duplicate removal prevents overfitting to repeated examples
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set visualization style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)

# ============================================================================
# STEP 1: LOAD THE DATASET
# ============================================================================
print("=" * 70)
print("STEP 1: LOADING DATA")
print("=" * 70)

# Load data with latin-1 encoding (handles special characters)
# INTERVIEW TIP: Explain that latin-1 encoding handles SMS special characters
df = pd.read_csv('spam.csv', encoding='latin-1')

print(f"\n✓ Dataset loaded successfully!")
print(f"  Initial shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\n  First few rows:")
print(df.head(3))

print(f"\n  Column names: {df.columns.tolist()}")
print(f"\n  Data types:\n{df.dtypes}")

# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: DATA CLEANING")
print("=" * 70)

# Check for missing values in each column
print(f"\n  Missing values per column:")
print(df.isnull().sum())

# INTERVIEW EXPLANATION: The dataset has extra unnamed columns with mostly NaN values
# These are artifacts from the CSV structure - we don't need them
print(f"\n  Dropping unnecessary columns...")
df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])

# Rename columns for clarity
# INTERVIEW TIP: Good practice to use descriptive names
df = df.rename(columns={'v1': 'target', 'v2': 'text'})

print(f"✓ Cleaned dataset shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")

# ============================================================================
# STEP 3: LABEL ENCODING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: LABEL ENCODING")
print("=" * 70)

# INTERVIEW EXPLANATION:
# Machine learning models work with numbers, not text labels
# We convert 'ham' -> 0 and 'spam' -> 1
# This is called Label Encoding

from sklearn.preprocessing import LabelEncoder

print(f"\n  Original label distribution:")
print(df['target'].value_counts())

encoder = LabelEncoder()
df['target'] = encoder.fit_transform(df['target'])

print(f"\n  After encoding (ham=0, spam=1):")
print(df['target'].value_counts())
print(f"\n  Sample of encoded data:")
print(df[['target', 'text']].head())

# ============================================================================
# STEP 4: HANDLE DUPLICATES
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: CHECKING AND REMOVING DUPLICATES")
print("=" * 70)

# INTERVIEW EXPLANATION:
# Duplicates can cause data leakage and overfitting
# If same message appears in train and test, model will seem better than it is

num_duplicates = df.duplicated().sum()
print(f"\n  Number of duplicate rows: {num_duplicates}")

if num_duplicates > 0:
    print(f"  Removing duplicates...")
    df = df.drop_duplicates(keep='first')
    print(f"✓ Removed {num_duplicates} duplicates")

print(f"\n  Final dataset shape: {df.shape}")

# ============================================================================
# STEP 5: FINAL VERIFICATION
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: FINAL DATA QUALITY CHECK")
print("=" * 70)

print(f"\n  Missing values: {df.isnull().sum().sum()}")
print(f"  Duplicates: {df.duplicated().sum()}")
print(f"  Total records: {len(df)}")
print(f"\n  Class distribution:")
print(f"    Ham (0):  {(df['target'] == 0).sum()} ({(df['target'] == 0).sum() / len(df) * 100:.2f}%)")
print(f"    Spam (1): {(df['target'] == 1).sum()} ({(df['target'] == 1).sum() / len(df) * 100:.2f}%)")

# INTERVIEW TIP: Mention that this is an imbalanced dataset
# Spam is only ~13% of data - this is realistic for spam detection
print(f"\n  ⚠️  This is an IMBALANCED dataset - important for model evaluation!")

# Visualize class distribution
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
df['target'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Class Distribution (Count)')
plt.xlabel('Class (0=Ham, 1=Spam)')
plt.ylabel('Count')
plt.xticks(rotation=0)

plt.subplot(1, 2, 2)
plt.pie(df['target'].value_counts(), labels=['Ham', 'Spam'], 
        autopct='%1.1f%%', colors=['green', 'red'], startangle=90)
plt.title('Class Distribution (Percentage)')

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Visualization saved as 'class_distribution.png'")

# Save cleaned data
df.to_csv('spam_cleaned.csv', index=False)
print(f"\n✓ Cleaned data saved as 'spam_cleaned.csv'")

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETE!")
print("=" * 70)

"""
KEY INTERVIEW POINTS TO REMEMBER:
==================================

1. ENCODING: Why we encode labels
   - ML algorithms need numerical input
   - ham=0, spam=1 is arbitrary but consistent

2. DUPLICATES: Why we remove them
   - Prevent data leakage
   - Avoid overfitting to repeated examples
   - Get true model performance

3. IMBALANCED DATA: Why it matters
   - Accuracy alone can be misleading
   - Need precision, recall, F1-score
   - In this case: 87% accuracy by always predicting "ham"!

4. DATA QUALITY: Foundation of ML
   - Clean data = Better models
   - "Garbage in, garbage out"
   - Always validate your data first
"""