from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, GlobalAveragePooling1D, Dropout, SimpleRNN, LSTM,Bidirectional,BatchNormalization
from tensorflow.keras.optimizers import Adam

def build_dense(vocab_size, max_len,embed_dim=128):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len),
        GlobalAveragePooling1D(),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.4),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_rnn(vocab_size, max_len,units=64,embed_dim=128):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len),
        Bidirectional(SimpleRNN(units,return_sequences=False)),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_lstm(vocab_size, max_len,units=128,embed_dim=128):
    model = Sequential([
        Embedding(vocab_size, embed_dim, input_length=max_len),
        Bidirectional(LSTM(units,dropout=0.2,recurrent_dropout=0.2)),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model