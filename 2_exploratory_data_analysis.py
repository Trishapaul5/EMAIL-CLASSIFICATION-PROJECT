"""
SMS SPAM CLASSIFIER - PART 2: EXPLORATORY DATA ANALYSIS (EDA)
==============================================================

INTERVIEW EXPLANATION:
----------------------
EDA helps us understand the data before modeling.
We analyze patterns, statistics, and characteristics that distinguish spam from ham.

WHY EDA MATTERS:
- Discover features that separate classes
- Understand data distribution
- Find patterns the model can learn
- Validate assumptions
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from collections import Counter
from wordcloud import WordCloud

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)  # Additional tokenizer data
nltk.download('stopwords', quiet=True)
print("✓ NLTK data ready\n")

# Load cleaned data
df = pd.read_csv('spam_cleaned.csv')
print(f"Loaded {len(df)} messages\n")

# ============================================================================
# STEP 1: FEATURE ENGINEERING - CREATE NEW FEATURES
# ============================================================================
print("=" * 70)
print("STEP 1: FEATURE ENGINEERING")
print("=" * 70)

# INTERVIEW EXPLANATION:
# We create features that might help distinguish spam from ham:
# 1. num_characters - Spam messages tend to be longer
# 2. num_words - More words might indicate spam
# 3. num_sentences - Message structure analysis

print("\n  Creating new features:")
print("    - Number of characters")
print("    - Number of words")
print("    - Number of sentences")

df['num_characters'] = df['text'].apply(len)
df['num_words'] = df['text'].apply(lambda x: len(nltk.word_tokenize(x)))
df['num_sentences'] = df['text'].apply(lambda x: len(nltk.sent_tokenize(x)))

print(f"\n✓ Features created!")
print(f"\n  Sample data with new features:")
print(df[['target', 'num_characters', 'num_words', 'num_sentences', 'text']].head())

# ============================================================================
# STEP 2: STATISTICAL ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: STATISTICAL ANALYSIS")
print("=" * 70)

# Overall statistics
print("\n  Overall Statistics:")
print(df[['num_characters', 'num_words', 'num_sentences']].describe())

# Compare spam vs ham
print("\n  HAM (Non-Spam) Statistics:")
ham_stats = df[df['target'] == 0][['num_characters', 'num_words', 'num_sentences']].describe()
print(ham_stats)

print("\n  SPAM Statistics:")
spam_stats = df[df['target'] == 1][['num_characters', 'num_words', 'num_sentences']].describe()
print(spam_stats)

# INTERVIEW INSIGHT:
print("\n" + "=" * 70)
print("KEY OBSERVATIONS:")
print("=" * 70)
print(f"\n  Average characters - Ham: {ham_stats.loc['mean', 'num_characters']:.1f}, "
      f"Spam: {spam_stats.loc['mean', 'num_characters']:.1f}")
print(f"  Average words - Ham: {ham_stats.loc['mean', 'num_words']:.1f}, "
      f"Spam: {spam_stats.loc['mean', 'num_words']:.1f}")
print(f"\n  → Spam messages are typically LONGER than ham messages!")
print(f"  → This is a useful discriminating feature")

# ============================================================================
# STEP 3: VISUALIZATIONS - DISTRIBUTIONS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: CREATING VISUALIZATIONS")
print("=" * 70)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Character count distribution
axes[0, 0].hist(df[df['target'] == 0]['num_characters'], bins=50, 
                alpha=0.6, color='green', label='Ham', density=True)
axes[0, 0].hist(df[df['target'] == 1]['num_characters'], bins=50, 
                alpha=0.6, color='red', label='Spam', density=True)
axes[0, 0].set_xlabel('Number of Characters')
axes[0, 0].set_ylabel('Density')
axes[0, 0].set_title('Distribution of Message Length (Characters)')
axes[0, 0].legend()

# 2. Word count distribution
axes[0, 1].hist(df[df['target'] == 0]['num_words'], bins=50, 
                alpha=0.6, color='green', label='Ham', density=True)
axes[0, 1].hist(df[df['target'] == 1]['num_words'], bins=50, 
                alpha=0.6, color='red', label='Spam', density=True)
axes[0, 1].set_xlabel('Number of Words')
axes[0, 1].set_ylabel('Density')
axes[0, 1].set_title('Distribution of Word Count')
axes[0, 1].legend()

# 3. Sentence count distribution
axes[1, 0].hist(df[df['target'] == 0]['num_sentences'], bins=20, 
                alpha=0.6, color='green', label='Ham')
axes[1, 0].hist(df[df['target'] == 1]['num_sentences'], bins=20, 
                alpha=0.6, color='red', label='Spam')
axes[1, 0].set_xlabel('Number of Sentences')
axes[1, 0].set_ylabel('Count')
axes[1, 0].set_title('Distribution of Sentence Count')
axes[1, 0].legend()

# 4. Correlation heatmap
correlation_matrix = df[['target', 'num_characters', 'num_words', 'num_sentences']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            ax=axes[1, 1], fmt='.2f')
axes[1, 1].set_title('Feature Correlation Matrix')

plt.tight_layout()
plt.savefig('eda_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Distribution plots saved as 'eda_distributions.png'")

# ============================================================================
# STEP 4: WORD ANALYSIS - WORD CLOUDS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: WORD CLOUD ANALYSIS")
print("=" * 70)

# INTERVIEW EXPLANATION:
# Word clouds visualize the most frequent words
# Helps identify spam keywords like "free", "win", "call", "claim"

# Create word corpus for spam
print("\n  Creating spam word corpus...")
spam_corpus = []
for msg in df[df['target'] == 1]['text'].tolist():
    for word in msg.split():
        spam_corpus.append(word.lower())

# Create word corpus for ham
print("  Creating ham word corpus...")
ham_corpus = []
for msg in df[df['target'] == 0]['text'].tolist():
    for word in msg.split():
        ham_corpus.append(word.lower())

# Generate word clouds
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

wc = WordCloud(width=600, height=400, min_font_size=10, 
               background_color='white', colormap='Reds')
spam_wc = wc.generate(' '.join(spam_corpus))

axes[0].imshow(spam_wc, interpolation='bilinear')
axes[0].set_title('Most Common Words in SPAM Messages', fontsize=14, fontweight='bold')
axes[0].axis('off')

wc = WordCloud(width=600, height=400, min_font_size=10, 
               background_color='white', colormap='Greens')
ham_wc = wc.generate(' '.join(ham_corpus))

axes[1].imshow(ham_wc, interpolation='bilinear')
axes[1].set_title('Most Common Words in HAM Messages', fontsize=14, fontweight='bold')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('wordclouds.png', dpi=300, bbox_inches='tight')
print("✓ Word clouds saved as 'wordclouds.png'")

# ============================================================================
# STEP 5: TOP 30 MOST COMMON WORDS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: TOP COMMON WORDS ANALYSIS")
print("=" * 70)

# Top spam words
spam_words = Counter(spam_corpus).most_common(30)
spam_df_words = pd.DataFrame(spam_words, columns=['word', 'count'])

print("\n  Top 10 SPAM words:")
print(spam_df_words.head(10).to_string(index=False))

# Top ham words
ham_words = Counter(ham_corpus).most_common(30)
ham_df_words = pd.DataFrame(ham_words, columns=['word', 'count'])

print("\n  Top 10 HAM words:")
print(ham_df_words.head(10).to_string(index=False))

# Visualize top words
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Spam words bar plot
axes[0].barh(spam_df_words['word'][:20][::-1], spam_df_words['count'][:20][::-1], color='red', alpha=0.7)
axes[0].set_xlabel('Frequency')
axes[0].set_title('Top 20 Most Common Words in SPAM Messages', fontsize=12, fontweight='bold')
axes[0].grid(axis='x', alpha=0.3)

# Ham words bar plot
axes[1].barh(ham_df_words['word'][:20][::-1], ham_df_words['count'][:20][::-1], color='green', alpha=0.7)
axes[1].set_xlabel('Frequency')
axes[1].set_title('Top 20 Most Common Words in HAM Messages', fontsize=12, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('top_words.png', dpi=300, bbox_inches='tight')
print("\n✓ Top words visualization saved as 'top_words.png'")

# ============================================================================
# STEP 6: KEY SPAM INDICATORS
# ============================================================================
print("\n" + "=" * 70)
print("KEY SPAM INDICATORS DISCOVERED:")
print("=" * 70)

# Find words more common in spam
spam_word_freq = Counter(spam_corpus)
ham_word_freq = Counter(ham_corpus)

# Calculate spam-to-ham ratio for common words
spam_indicators = []
for word, spam_count in spam_word_freq.most_common(100):
    if spam_count > 20:  # Only words appearing frequently
        ham_count = ham_word_freq.get(word, 1)
        ratio = spam_count / ham_count
        if ratio > 2:  # Word appears 2x more in spam
            spam_indicators.append((word, ratio, spam_count))

spam_indicators.sort(key=lambda x: x[1], reverse=True)

print("\n  Words that strongly indicate SPAM (sorted by spam/ham ratio):")
for i, (word, ratio, count) in enumerate(spam_indicators[:15], 1):
    print(f"  {i:2d}. '{word:15s}' - {ratio:5.1f}x more common in spam (appears {count} times)")

print("\n" + "=" * 70)
print("EDA COMPLETE!")
print("=" * 70)

"""
KEY INTERVIEW TAKEAWAYS:
========================

1. FEATURE ENGINEERING:
   - Created numerical features from text (length, word count, etc.)
   - These features help the model learn patterns
   - Spam messages are typically longer

2. STATISTICAL INSIGHTS:
   - Spam has ~140 characters on average vs ~70 for ham
   - Clear separation in distributions = good for ML
   - Correlation shows features are related to target

3. WORD PATTERNS:
   - Spam keywords: call, free, text, win, prize, claim, urgent
   - Ham keywords: normal conversation words (ok, sorry, love, home)
   - Word frequency is a strong signal

4. VISUALIZATION IMPORTANCE:
   - Helps stakeholders understand the problem
   - Validates our approach
   - Shows model will have clear patterns to learn

5. CLASS IMBALANCE:
   - 87% ham, 13% spam
   - Need to consider this in model evaluation
   - Precision is more important than accuracy
"""