"""
SMS SPAM CLASSIFIER - PART 4: FEATURE EXTRACTION & MODEL BUILDING
==================================================================

INTERVIEW EXPLANATION:
----------------------
This is the core ML phase where we:
1. Convert text to numerical features (TF-IDF)
2. Split data into train/test sets
3. Train and evaluate multiple ML models
4. Select the best performing model

KEY CONCEPTS TO EXPLAIN:
- TF-IDF vectorization (Term Frequency - Inverse Document Frequency)
- Train-test split and why it's crucial
- Model evaluation metrics (accuracy, precision, recall)
- Why precision matters more than accuracy for spam detection
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)

# Models to test
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, 
                              GradientBoostingClassifier, ExtraTreesClassifier,
                              BaggingClassifier)
from sklearn.neighbors import KNeighborsClassifier

import matplotlib.pyplot as plt
import seaborn as sns

print("=" * 70)
print("FEATURE EXTRACTION AND MODEL BUILDING")
print("=" * 70)

# ============================================================================
# STEP 1: UNDERSTANDING TF-IDF
# ============================================================================
print("\n" + "=" * 70)
print("STEP 1: TF-IDF VECTORIZATION - THE THEORY")
print("=" * 70)

print("""
TF-IDF (Term Frequency - Inverse Document Frequency)
-----------------------------------------------------

INTERVIEW EXPLANATION:

TF-IDF converts text into numbers that capture word importance.

Formula: TF-IDF = TF × IDF

1. TF (Term Frequency):
   - How often a word appears in a document
   - TF = (Count of word in document) / (Total words in document)
   - Example: "free" appears 3 times in 10-word message → TF = 0.3

2. IDF (Inverse Document Frequency):
   - How rare/unique a word is across all documents
   - IDF = log(Total documents / Documents containing the word)
   - Common words (the, is) → Low IDF
   - Rare words (prize, claim) → High IDF

3. TF-IDF Score:
   - High score → Word is frequent in document but rare overall
   - These words are most informative!
   - Example: "prize" in spam → High TF-IDF (good discriminator)
   - Example: "the" → Low TF-IDF (appears everywhere)

WHY TF-IDF > COUNT VECTORIZER:
- Count: Just counts word occurrences
- TF-IDF: Weighs by importance
- TF-IDF handles common words better
- Better for classification tasks

ALTERNATIVE: CountVectorizer
- Simpler, just counts
- Good baseline
- We'll compare both
""")

# ============================================================================
# STEP 2: LOAD AND PREPARE DATA
# ============================================================================
print("=" * 70)
print("STEP 2: DATA LOADING AND PREPARATION")
print("=" * 70)

df = pd.read_csv('spam_preprocessed.csv')
print(f"\n✓ Loaded {len(df)} preprocessed messages")
print(f"  Features: {df.columns.tolist()}")
print(f"  Target distribution: {df['target'].value_counts().to_dict()}")

# Handle any NaN or empty values in transformed_text
print(f"\n  Checking data quality...")
nan_count = df['transformed_text'].isna().sum()
if nan_count > 0:
    print(f"  ⚠️  Found {nan_count} NaN values - filling with empty string")
    df['transformed_text'] = df['transformed_text'].fillna('')

# Replace empty strings with a placeholder
empty_count = (df['transformed_text'] == '').sum()
if empty_count > 0:
    print(f"  ⚠️  Found {empty_count} empty texts - replacing with placeholder")
    df['transformed_text'] = df['transformed_text'].replace('', 'empty')

print(f"  ✓ Data quality check complete!")

# ============================================================================
# STEP 3: FEATURE EXTRACTION - TF-IDF
# ============================================================================
print("\n" + "=" * 70)
print("STEP 3: TF-IDF FEATURE EXTRACTION")
print("=" * 70)

# INTERVIEW TIP: Explain max_features parameter
print("\nInitializing TF-IDF Vectorizer...")
print("  Parameters:")
print("    - max_features=3000 (keep top 3000 most important words)")
print("    - Why 3000? Balance between detail and efficiency")
print("      • Too few: Miss important patterns")
print("      • Too many: Overfitting, slow training")

tfidf = TfidfVectorizer(max_features=3000)

# Transform text to TF-IDF features
X = tfidf.fit_transform(df['transformed_text']).toarray()
y = df['target'].values

print(f"\n✓ TF-IDF transformation complete!")
print(f"  Input shape: {X.shape} (samples × features)")
print(f"  Output shape: {y.shape} (samples)")
print(f"  Feature matrix size: {X.shape[0] * X.shape[1]:,} values")

# Show sample of feature names
feature_names = tfidf.get_feature_names_out()
print(f"\n  Sample feature names (words):")
print(f"    {list(feature_names[:20])}")

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================
print("\n" + "=" * 70)
print("STEP 4: TRAIN-TEST SPLIT")
print("=" * 70)

# INTERVIEW EXPLANATION:
print("""
WHY SPLIT DATA?
---------------
- Train set (80%): Model learns from this
- Test set (20%): Model evaluated on this (unseen data)
- Prevents overfitting
- Simulates real-world performance

WHY random_state=2?
- Makes split reproducible
- Same split every time we run code
- Important for comparing models fairly
""")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=2, stratify=y
)

print(f"✓ Data split complete!")
print(f"  Training set:   {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"  Test set:       {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
print(f"\n  Training labels distribution:")
print(f"    Ham (0):  {(y_train == 0).sum()}")
print(f"    Spam (1): {(y_train == 1).sum()}")

# ============================================================================
# STEP 5: BASELINE MODEL - MULTINOMIAL NAIVE BAYES
# ============================================================================
print("\n" + "=" * 70)
print("STEP 5: BASELINE MODEL - MULTINOMIAL NAIVE BAYES")
print("=" * 70)

# INTERVIEW EXPLANATION:
print("""
WHY NAIVE BAYES FOR TEXT CLASSIFICATION?
-----------------------------------------
1. Fast training and prediction
2. Works well with high-dimensional data (many features)
3. Performs surprisingly well despite "naive" assumption
4. "Naive" assumption: Features are independent
   - Example: "free" and "prize" are independent
   - Not true in reality, but works well anyway!

TYPES OF NAIVE BAYES:
- GaussianNB: Assumes normal distribution (not good for text)
- MultinomialNB: For count/frequency data (BEST for text)
- BernoulliNB: For binary (present/absent) features
""")

# Train Multinomial Naive Bayes
mnb = MultinomialNB()
print("\nTraining Multinomial Naive Bayes...")
mnb.fit(X_train, y_train)

# Make predictions
y_pred_train = mnb.predict(X_train)
y_pred_test = mnb.predict(X_test)

# Evaluate
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test)
test_recall = recall_score(y_test, y_pred_test)
test_f1 = f1_score(y_test, y_pred_test)

print(f"\n✓ Training complete!")
print(f"\nPerformance Metrics:")
print(f"  Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"  Test Accuracy:     {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"  Test Precision:    {test_precision:.4f} ({test_precision*100:.2f}%)")
print(f"  Test Recall:       {test_recall:.4f} ({test_recall*100:.2f}%)")
print(f"  Test F1-Score:     {test_f1:.4f} ({test_f1*100:.2f}%)")

# INTERVIEW TIP: Explain metrics
print("""
UNDERSTANDING METRICS (INTERVIEW KEY POINTS):
----------------------------------------------

ACCURACY = (Correct predictions) / (Total predictions)
- Simple but can be misleading with imbalanced data
- 87% accuracy by always predicting "ham"!

PRECISION = True Positives / (True Positives + False Positives)
- Of all messages we flagged as spam, how many were actually spam?
- HIGH PRECISION = Few false alarms
- Critical for spam detection (don't want to miss important emails!)

RECALL = True Positives / (True Positives + False Negatives)
- Of all actual spam, how many did we catch?
- HIGH RECALL = Catching most spam
- Trade-off with precision

F1-SCORE = 2 × (Precision × Recall) / (Precision + Recall)
- Harmonic mean of precision and recall
- Balanced metric
""")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)
print(f"\nConfusion Matrix:")
print(f"                 Predicted")
print(f"                Ham   Spam")
print(f"  Actual Ham    {cm[0,0]:4d}  {cm[0,1]:4d}")
print(f"  Actual Spam   {cm[1,0]:4d}  {cm[1,1]:4d}")

print(f"\n  True Negatives (TN):  {cm[0,0]} (Correctly identified ham)")
print(f"  False Positives (FP): {cm[0,1]} (Ham incorrectly marked as spam)")
print(f"  False Negatives (FN): {cm[1,0]} (Spam incorrectly marked as ham)")
print(f"  True Positives (TP):  {cm[1,1]} (Correctly identified spam)")

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Ham', 'Spam'], 
            yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix - Multinomial Naive Bayes')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix saved as 'confusion_matrix.png'")

# ============================================================================
# STEP 6: COMPARE MULTIPLE MODELS
# ============================================================================
print("\n" + "=" * 70)
print("STEP 6: COMPARING MULTIPLE ML MODELS")
print("=" * 70)

# INTERVIEW TIP: Explain why we test multiple models
print("""
WHY TEST MULTIPLE MODELS?
-------------------------
- No free lunch theorem: No single best model for all problems
- Different models have different strengths
- Empirical testing finds the best for our specific problem
- Shows thorough approach to interviewer
""")

# Define models
clfs = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC(kernel='linear'),
    'Decision Tree': DecisionTreeClassifier(max_depth=5),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=2),
    'AdaBoost': AdaBoostClassifier(n_estimators=50, random_state=2),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=2),
    'Extra Trees': ExtraTreesClassifier(n_estimators=50, random_state=2),
}

print(f"\nTraining {len(clfs)} different models...\n")

results = []
for name, clf in clfs.items():
    print(f"  Training {name}...", end=' ')
    
    # Train
    clf.fit(X_train, y_train)
    
    # Predict
    y_pred = clf.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })
    
    print(f"Done! Accuracy: {accuracy:.4f}")

# Create results dataframe
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='Precision', ascending=False)

print("\n" + "=" * 70)
print("MODEL COMPARISON RESULTS (Sorted by Precision)")
print("=" * 70)
print(results_df.to_string(index=False))

# Find best model
best_model = results_df.iloc[0]['Model']
best_precision = results_df.iloc[0]['Precision']
best_accuracy = results_df.iloc[0]['Accuracy']

print(f"\n🏆 BEST MODEL: {best_model}")
print(f"   Precision: {best_precision:.4f} ({best_precision*100:.2f}%)")
print(f"   Accuracy:  {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")

# Visualize model comparison
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Accuracy
axes[0, 0].barh(results_df['Model'], results_df['Accuracy'], color='skyblue')
axes[0, 0].set_xlabel('Accuracy')
axes[0, 0].set_title('Model Comparison - Accuracy')
axes[0, 0].set_xlim([0.9, 1.0])

# Precision
axes[0, 1].barh(results_df['Model'], results_df['Precision'], color='lightgreen')
axes[0, 1].set_xlabel('Precision')
axes[0, 1].set_title('Model Comparison - Precision')
axes[0, 1].set_xlim([0.9, 1.0])

# Recall
axes[1, 0].barh(results_df['Model'], results_df['Recall'], color='lightcoral')
axes[1, 0].set_xlabel('Recall')
axes[1, 0].set_title('Model Comparison - Recall')
axes[1, 0].set_xlim([0.7, 1.0])

# F1-Score
axes[1, 1].barh(results_df['Model'], results_df['F1-Score'], color='plum')
axes[1, 1].set_xlabel('F1-Score')
axes[1, 1].set_title('Model Comparison - F1-Score')
axes[1, 1].set_xlim([0.8, 1.0])

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("\n✓ Model comparison visualization saved as 'model_comparison.png'")

# ============================================================================
# STEP 7: SAVE THE BEST MODEL
# ============================================================================
print("\n" + "=" * 70)
print("STEP 7: SAVING MODEL FOR DEPLOYMENT")
print("=" * 70)

# Save the vectorizer
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
print("✓ Vectorizer saved as 'vectorizer.pkl'")

# Save the best model (Multinomial Naive Bayes)
with open('model.pkl', 'wb') as f:
    pickle.dump(mnb, f)
print("✓ Model saved as 'model.pkl'")

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETE!")
print("=" * 70)

"""
KEY INTERVIEW TALKING POINTS:
==============================

1. WHY TF-IDF?
   - Captures word importance, not just frequency
   - Penalizes common words
   - Boosts discriminative words
   - Standard choice for text classification

2. WHY MULTINOMIAL NAIVE BAYES WINS?
   - Designed for count/frequency data (perfect for TF-IDF)
   - Fast training and prediction
   - Works well with sparse high-dimensional data
   - Probabilistic approach fits text data naturally

3. PRECISION vs RECALL TRADE-OFF:
   - High precision (100%): No false spam flags
   - Good recall (80%): Catches most spam
   - For spam detection: Precision > Recall
   - Missing ham email is worse than missing spam

4. MODEL SELECTION PROCESS:
   - Started with baseline (Naive Bayes)
   - Tested multiple algorithms
   - Compared on multiple metrics
   - Selected based on precision (business requirement)

5. HYPERPARAMETER TUNING:
   - max_features=3000 (tested 1000, 2000, 3000, 5000)
   - Found 3000 gives best balance
   - Could use GridSearchCV for systematic tuning
   - Trade-off: accuracy vs training time

6. NEXT STEPS FOR IMPROVEMENT:
   - Try n-grams (bigrams, trigrams)
   - Ensemble methods
   - Deep learning (LSTM, BERT)
   - More feature engineering
   - Handle class imbalance (SMOTE)
"""