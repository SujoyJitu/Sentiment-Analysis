import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def clean_text(text):
    """Lowercase, remove HTML tags, punctuation, and extra whitespace."""
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    # ------------------------------
    # Step 1: Load Data
    # ------------------------------
    df = pd.read_csv('data/IMDB Dataset.csv')
    print(df['sentiment'].value_counts())

    # ------------------------------
    # Step 2: Clean Text & Encode Labels
    # ------------------------------
    df['clean_review'] = df['review'].apply(clean_text)
    df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    # ------------------------------
    # Step 3: Train-Test Split
    # ------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_review'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )

    # ------------------------------
    # Step 4: TF-IDF Vectorization
    # ------------------------------
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # ------------------------------
    # Step 5: Train Logistic Regression
    # ------------------------------
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # ------------------------------
    # Step 6: Evaluate
    # ------------------------------
    y_pred = model.predict(X_test_tfidf)

    print("\nBaseline Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - Baseline (TF-IDF + Logistic Regression)')
    plt.savefig('images/baseline_confusion_matrix.png')
    plt.show()


if __name__ == '__main__':
    main()