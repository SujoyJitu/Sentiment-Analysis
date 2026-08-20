import re
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

VOCAB_SIZE = 10000
MAX_LEN = 200
EMBED_DIM = 100
HIDDEN_DIM = 128
BATCH_SIZE = 64
NUM_EPOCHS = 5
LEARNING_RATE = 0.001


# ------------------------------
# Text Preprocessing
# ------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    return text.split()


def build_vocab(texts, vocab_size):
    all_words = []
    for text in texts:
        all_words.extend(tokenize(text))

    word_counts = Counter(all_words)
    most_common = word_counts.most_common(vocab_size - 2)

    vocab = {word: idx + 2 for idx, (word, count) in enumerate(most_common)}
    vocab['<PAD>'] = 0
    vocab['<UNK>'] = 1
    return vocab


def encode_text(text, vocab, max_len):
    tokens = tokenize(text)
    encoded = [vocab.get(word, vocab['<UNK>']) for word in tokens]

    if len(encoded) < max_len:
        encoded += [vocab['<PAD>']] * (max_len - len(encoded))
    else:
        encoded = encoded[:max_len]
    return encoded


# ------------------------------
# Dataset
# ------------------------------
class ReviewDataset(Dataset):
    def __init__(self, encoded_texts, labels):
        self.texts = torch.tensor(encoded_texts, dtype=torch.long)
        self.labels = torch.tensor(labels.values, dtype=torch.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


# ------------------------------
# Model
# ------------------------------
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim=1):
        super(SentimentLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        out = self.fc(hidden[-1])
        return self.sigmoid(out)


# ------------------------------
# Train & Evaluate
# ------------------------------
def train_model(model, train_loader, device):
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_losses = []

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0

        for texts, labels in train_loader:
            texts, labels = texts.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(texts).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}, Loss: {avg_loss:.4f}")

    return train_losses


def evaluate_model(model, test_loader, device):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for texts, labels in test_loader:
            texts = texts.to(device)
            outputs = model(texts).squeeze()
            preds = (outputs.cpu().numpy() >= 0.5).astype(int)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    print("\nLSTM Accuracy:", accuracy_score(all_labels, all_preds))
    print("\nClassification Report:\n", classification_report(all_labels, all_preds))


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # ------------------------------
    # Step 1: Load & Clean Data
    # ------------------------------
    df = pd.read_csv('data/IMDB Dataset.csv')
    df['clean_review'] = df['review'].apply(clean_text)
    df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    # ------------------------------
    # Step 2: Train-Test Split
    # ------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_review'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )

    # ------------------------------
    # Step 3: Build Vocabulary & Encode
    # ------------------------------
    vocab = build_vocab(X_train, VOCAB_SIZE)
    print("Vocabulary size:", len(vocab))

    X_train_encoded = [encode_text(t, vocab, MAX_LEN) for t in X_train]
    X_test_encoded = [encode_text(t, vocab, MAX_LEN) for t in X_test]

    # ------------------------------
    # Step 4: DataLoaders
    # ------------------------------
    train_dataset = ReviewDataset(X_train_encoded, y_train)
    test_dataset = ReviewDataset(X_test_encoded, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ------------------------------
    # Step 5: Build & Train Model
    # ------------------------------
    model = SentimentLSTM(vocab_size=len(vocab), embed_dim=EMBED_DIM,
                           hidden_dim=HIDDEN_DIM).to(device)
    print(model)

    train_losses = train_model(model, train_loader, device)

    plt.plot(train_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss - LSTM')
    plt.savefig('images/lstm_training_loss.png')
    plt.show()

    # ------------------------------
    # Step 6: Evaluate
    # ------------------------------
    evaluate_model(model, test_loader, device)

    # ------------------------------
    # Step 7: Save Model (GitHub এ upload করার জন্য optional)
    # ------------------------------
    torch.save(model.state_dict(), 'sentiment_lstm_model.pth')
    print("Model saved as sentiment_lstm_model.pth")


if __name__ == '__main__':
    main()