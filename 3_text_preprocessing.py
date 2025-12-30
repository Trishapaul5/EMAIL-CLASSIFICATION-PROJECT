"""
SMS SPAM CLASSIFIER - PART 3: TEXT PREPROCESSING
=================================================

INTERVIEW EXPLANATION:
----------------------
Text preprocessing converts raw text into a clean, standardized format
that machine learning models can understand.

KEY CONCEPTS:
1. Lowercasing - Treat "Free" and "free" as the same word
2. Tokenization - Split text into individual words
3. Removing special characters - Keep only meaningful content
4. Removing stop words - Remove common words like "the", "is", "and"
5. Stemming - Reduce words to root form (running -> run, running)

WHY PREPROCESSING MATTERS:
- Reduces noise in data
- Standardizes text format
- Reduces vocabulary size
- Improves model performance
"""

import pandas as pd
import numpy as np
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)  # Additional tokenizer data
nltk.download('stopwords', quiet=True)

# Initialize stemmer
ps = PorterStemmer()

print("=" * 70)
print("TEXT PREPROCESSING PIPELINE")
print("=" * 70)

# ============================================================================
# STEP 1: UNDERSTANDING THE PREPROCESSING FUNCTION
# ============================================================================
print("\n" + "=" * 70)
print("STEP 1: THE PREPROCESSING PIPELINE")
print("=" * 70)

def transform_text(text):
    """
    Complete text preprocessing pipeline.
    
    INTERVIEW EXPLANATION OF EACH STEP:
    
    1. LOWERCASE: 
       - "Hello" and "hello" are treated the same
       - Reduces vocabulary size
       
    2. TOKENIZATION:
       - Splits text into words
       - "Hello world" -> ["Hello", "world"]
       
    3. ALPHANUMERIC FILTERING:
       - Keeps only letters and numbers
       - Removes punctuation, special characters
       - "hello!" -> "hello"
       
    4. STOP WORDS REMOVAL:
       - Removes common words with little meaning
       - "the", "is", "and", "to", etc.
       - Reduces noise, keeps meaningful words
       
    5. STEMMING:
       - Reduces words to root form
       - "running", "runs", "ran" -> "run"
       - Groups related words together
       - Uses Porter Stemmer algorithm
    
    Parameters:
    -----------
    text : str
        Raw input text message
        
    Returns:
    --------
    str
        Cleaned and processed text
    """
    
    # Step 1: Convert to lowercase
    text = text.lower()
    
    # Step 2: Tokenization - split into words
    text = nltk.word_tokenize(text)
    
    # Step 3: Keep only alphanumeric characters
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Step 4: Remove stop words and punctuation
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    
    text = y[:]
    y.clear()
    
    # Step 5: Stemming - reduce to root form
    for i in text:
        y.append(ps.stem(i))
    
    return " ".join(y)

# ============================================================================
# STEP 2: DEMONSTRATE PREPROCESSING WITH EXAMPLES
# ============================================================================
print("\n" + "=" * 70)
print("STEP 2: PREPROCESSING EXAMPLES")
print("=" * 70)

# Example messages
examples = [
    "URGENT! You have won a $1000 prize!!! Call now to claim!!!",
    "Hey, are you free this evening? Let's grab dinner together.",
    "Congratulations! You've been selected for a FREE vacation. Reply YES now.",
    "I'll be running late for the meeting. Sorry about that."
]

print("\nBEFORE AND AFTER PREPROCESSING:\n")
for i, text in enumerate(examples, 1):
    transformed = transform_text(text)
    print(f"Example {i}:")
    print(f"  BEFORE: {text}")
    print(f"  AFTER:  {transformed}")
    print(f"  Words reduced: {len(text.split())} -> {len(transformed.split())}")
    print()

# ============================================================================
# STEP 3: APPLY TO ENTIRE DATASET
# ============================================================================
print("=" * 70)
print("STEP 3: APPLYING TO ENTIRE DATASET")
print("=" * 70)

# Load the cleaned data
df = pd.read_csv('spam_cleaned.csv')
print(f"\nLoaded {len(df)} messages")

# Apply preprocessing
print("\nProcessing all messages...")
df['transformed_text'] = df['text'].apply(transform_text)

# Handle any empty results or NaN values
# (can happen if text was only special characters/stop words)
df['transformed_text'] = df['transformed_text'].fillna('')
df['transformed_text'] = df['transformed_text'].replace('', 'empty')  # Replace empty with placeholder

print("✓ Preprocessing complete!")
print(f"  Empty/minimal texts handled: {(df['transformed_text'] == 'empty').sum()}")

# Show comparison
print("\n" + "=" * 70)
print("BEFORE vs AFTER COMPARISON")
print("=" * 70)

sample_indices = [0, 100, 500, 1000]
for idx in sample_indices:
    print(f"\nMessage {idx} ({"SPAM" if df.iloc[idx]['target'] == 1 else "HAM"}):")
    print(f"  ORIGINAL: {df.iloc[idx]['text'][:80]}...")
    print(f"  CLEANED:  {df.iloc[idx]['transformed_text'][:80]}...")

# ============================================================================
# STEP 4: ANALYZE PREPROCESSING IMPACT
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: PREPROCESSING IMPACT ANALYSIS")
print("=" * 70)

# Calculate statistics
df['original_words'] = df['text'].apply(lambda x: len(x.split()))
df['processed_words'] = df['transformed_text'].apply(lambda x: len(x.split()))
df['reduction_percent'] = ((df['original_words'] - df['processed_words']) / 
                           df['original_words'] * 100)

print("\nWord count statistics:")
print(f"  Average original words:   {df['original_words'].mean():.1f}")
print(f"  Average processed words:  {df['processed_words'].mean():.1f}")
print(f"  Average reduction:        {df['reduction_percent'].mean():.1f}%")

# Vocabulary size
original_vocab = set()
processed_vocab = set()

for text in df['text']:
    original_vocab.update(text.lower().split())
    
for text in df['transformed_text']:
    processed_vocab.update(text.split())

print(f"\nVocabulary size:")
print(f"  Original vocabulary:  {len(original_vocab):,} unique words")
print(f"  Processed vocabulary: {len(processed_vocab):,} unique words")
print(f"  Reduction:            {(1 - len(processed_vocab)/len(original_vocab))*100:.1f}%")

# ============================================================================
# STEP 5: UNDERSTANDING STEMMING
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: STEMMING EXAMPLES")
print("=" * 70)

# INTERVIEW TIP: Show how stemming groups related words
stemming_examples = [
    ['running', 'runs', 'ran', 'runner'],
    ['happy', 'happiness', 'happier', 'happiest'],
    ['connect', 'connected', 'connecting', 'connection'],
    ['study', 'studies', 'studying', 'studied'],
    ['free', 'freedom', 'freely', 'freeing']
]

print("\nHow stemming groups related words:")
print("\nOriginal Words          → Stemmed Form")
print("-" * 50)
for word_family in stemming_examples:
    stems = [ps.stem(word) for word in word_family]
    print(f"{', '.join(word_family):30s} → {stems[0]}")

# ============================================================================
# STEP 6: SAVE PROCESSED DATA
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: SAVING PROCESSED DATA")
print("=" * 70)

# Keep only necessary columns
final_df = df[['target', 'text', 'transformed_text']].copy()

# Save to CSV
final_df.to_csv('spam_preprocessed.csv', index=False)
print(f"\n✓ Processed data saved as 'spam_preprocessed.csv'")
print(f"  Columns: {final_df.columns.tolist()}")
print(f"  Shape: {final_df.shape}")

# Show final sample
print("\nSample of processed data:")
print(final_df.head())

print("\n" + "=" * 70)
print("TEXT PREPROCESSING COMPLETE!")
print("=" * 70)

"""
KEY INTERVIEW POINTS:
=====================

1. WHY EACH PREPROCESSING STEP?

   LOWERCASING:
   - "Free" and "free" should be same
   - Reduces vocabulary size by ~50%
   
   TOKENIZATION:
   - Breaks text into processable units
   - Essential for word-level analysis
   
   ALPHANUMERIC FILTERING:
   - "!!!" adds no information
   - Punctuation varies but meaning same
   
   STOP WORDS REMOVAL:
   - "the", "is", "and" are too common
   - Don't help distinguish spam from ham
   - Reduce noise, improve signal
   
   STEMMING:
   - Groups word variations together
   - "win", "winning", "winner" → "win"
   - Reduces vocabulary, improves generalization

2. PORTER STEMMER vs LEMMATIZATION:
   - Stemmer: Fast, rule-based, sometimes crude
     - "running" → "run" (correct)
     - "universal" → "univers" (wrong but acceptable)
   - Lemmatizer: Slower, dictionary-based, more accurate
     - "running" → "run"
     - "better" → "good"
   - We use stemmer for speed and simplicity

3. IMPACT ON MODEL:
   - Vocabulary reduced by ~30-40%
   - Less features = faster training
   - Cleaner data = better patterns
   - Standardized format = consistent predictions

4. ALTERNATIVE APPROACHES:
   - TF-IDF already handles some of this
   - Deep learning (LSTM, BERT) can learn from raw text
   - For classical ML (Naive Bayes, SVM), preprocessing is crucial

5. WHEN NOT TO PREPROCESS HEAVILY:
   - Sentiment analysis (punctuation matters: "Good!" vs "Good.")
   - Named entity recognition (capitals matter)
   - Deep learning models that learn from context
"""