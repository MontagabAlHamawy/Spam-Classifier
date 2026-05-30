import os
import numpy as np

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split


SEQUENCE_LENGTH = 100
EMBEDDING_SIZE = 100
TEST_SIZE = 0.25
BATCH_SIZE = 64
EPOCHS = 20

label2int = {
    "ham": 0,
    "spam": 1
}

int2label = {
    0: "ham",
    1: "spam"
}


def load_data():
    texts = []
    labels = []

    file_path = "data/SMSSpamCollection"

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            split = line.split()
            labels.append(split[0].strip())
            texts.append(" ".join(split[1:]).strip())

    return texts, labels


def prepare_data():
    X, y = load_data()

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(X)

    X = tokenizer.texts_to_sequences(X)
    X = pad_sequences(X, maxlen=SEQUENCE_LENGTH)

    y = [label2int[label] for label in y]
    y = to_categorical(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=7
    )

    return X_train, X_test, y_train, y_test, tokenizer


def build_model(tokenizer):
    model = Sequential()

    model.add(
        Embedding(
            input_dim=len(tokenizer.word_index) + 1,
            output_dim=EMBEDDING_SIZE,
            input_length=SEQUENCE_LENGTH
        )
    )

    model.add(
        LSTM(128)
    )

    model.add(
        Dropout(0.3)
    )

    model.add(
        Dense(
            2,
            activation="softmax"
        )
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    return model


def predict_message(model, tokenizer, text):
    sequence = tokenizer.texts_to_sequences([text])

    sequence = pad_sequences(
        sequence,
        maxlen=SEQUENCE_LENGTH
    )

    prediction = model.predict(sequence)

    result = np.argmax(prediction)

    return int2label[result]


def main():
    print("[+] Loading and preparing data...")

    X_train, X_test, y_train, y_test, tokenizer = prepare_data()

    print("X_train.shape:", X_train.shape)
    print("X_test.shape:", X_test.shape)
    print("y_train.shape:", y_train.shape)
    print("y_test.shape:", y_test.shape)

    print("[+] Building model...")

    model = build_model(tokenizer)

    print("[+] Training model...")

    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        verbose=1
    )

    print("[+] Evaluating model...")

    loss, accuracy = model.evaluate(X_test, y_test)

    print(f"Loss: {loss}")
    print(f"Accuracy: {accuracy * 100:.2f}%")

    print("\n[+] Testing predictions:")

    spam_text = "Congratulations! You have won 100,000 dollars this week, click here to claim fast"
    ham_text = "Hello everyone my name is moayad and I am a master student, can you do me a favor?"

    print("Message 1:", spam_text)
    print("Prediction:", predict_message(model, tokenizer, spam_text))

    print("\nMessage 2:", ham_text)
    print("Prediction:", predict_message(model, tokenizer, ham_text))


if __name__ == "__main__":
    main()