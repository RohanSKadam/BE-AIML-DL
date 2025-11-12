import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Embedding, Lambda
import tensorflow.keras.backend as K
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Data Preparation ---

# Sample corpus (A slightly larger one for better embedding results)
corpus = """
Natural language processing (NLP) is a subfield of computer science, 
information engineering, and artificial intelligence concerned with 
the interactions between computers and human (natural) languages.
NLP is a challenging field, with a goal of filling the gap between human 
communication and computer understanding.
"""

# Tokenize the corpus
tokenizer = Tokenizer()
tokenizer.fit_on_texts([corpus])
word_index = tokenizer.word_index
vocab_size = len(word_index) + 1 # +1 for the Keras reserved index 0

print(f"Vocabulary size: {vocab_size}")

# Convert corpus to sequences of integers
sequences = tokenizer.texts_to_sequences([corpus])[0]
print(f"Total tokens: {len(sequences)}")

# --- 2. Generate Training Data (CBOW structure) ---
context_window = 2
max_context_length = 2 * context_window # Max number of context words per target

data_cbow = []
target_cbow = []

for i, word in enumerate(sequences):
    context_start = max(0, i - context_window)
    context_end = min(len(sequences), i + context_window + 1)
    
    # Get all context indices around the target word, excluding the target itself
    context_indices = sequences[context_start:i] + sequences[i+1:context_end]
    
    if context_indices:
        data_cbow.append(context_indices)
        target_cbow.append(word)

# Fix for ValueError: Pad sequences to a uniform length
# This step ensures all input contexts are the same size, filling shorter ones with 0s.
data_cbow_padded = pad_sequences(data_cbow, 
                                 maxlen=max_context_length, 
                                 padding='pre', 
                                 dtype='int32')

# Convert to NumPy arrays
data_cbow = np.array(data_cbow_padded)
target_cbow = np.array(target_cbow)

print(f"\nCBOW data shape (PADDED): {data_cbow.shape}") 
print(f"CBOW target shape: {target_cbow.shape}")

# --- 3. Model Building (CBOW Architecture) ---
embedding_dim = 10 # Dimension of the word embeddings

# Input: fixed length context sequence (e.g., 4 indices)
cbow_input = Input(shape=(max_context_length,), name='cbow_input') 

# Embedding Layer
embedding = Embedding(input_dim=vocab_size, 
                      output_dim=embedding_dim, 
                      name='word_embedding')
embedded_contexts = embedding(cbow_input) 

# Lambda Layer to average the context embeddings (Core of CBOW)
# K.mean averages over the second axis (axis=1), which holds the context words.
def average_embeddings(embedded_sequences):
    # Sum the non-zero embeddings (handles padding) and divide by count
    # Note: K.sum/K.mean will generally treat 0 as a valid value. For simplicity and 
    # since '0' is the padding index, K.mean works adequately here.
    return K.mean(embedded_sequences, axis=1)

averaged_context = Lambda(average_embeddings, 
                          output_shape=(embedding_dim,), 
                          name='average_context')(embedded_contexts)

# Output layer: predicts the target word (softmax over vocabulary)
cbow_output = Dense(vocab_size, activation='softmax', name='output_layer')(averaged_context)

# Create the CBOW model
cbow_model = Model(inputs=cbow_input, outputs=cbow_output)

# Compile the model
cbow_model.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy', 
                   metrics=['accuracy'])

cbow_model.summary()

# --- 4. Training ---
print("\nTraining the CBOW model...")
# Training for a sufficient number of epochs to learn context
history_cbow = cbow_model.fit(data_cbow, target_cbow, 
                              epochs=300, 
                              batch_size=16, 
                              verbose=0) 

print(f"Training finished. Final Loss: {history_cbow.history['loss'][-1]:.4f}")

# --- 5. Output ---
print("\nExtracting word embeddings.")

# Extract the word embeddings from the embedding layer
# Index 0 of get_weights() contains the embedding matrix
word_embeddings = cbow_model.get_layer('word_embedding').get_weights()[0]

print(f"Shape of word embeddings: {word_embeddings.shape}") 

# Display embeddings for a few words
print("\nLearned Word Embeddings (First 5 dimensions):")
# Note: Index 0 is the padding/unknown token, so we skip it.
for word, i in word_index.items():
    if i < vocab_size:
        print(f"'{word}': {word_embeddings[i][:5]}...")