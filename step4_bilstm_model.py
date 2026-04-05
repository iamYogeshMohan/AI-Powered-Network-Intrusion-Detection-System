import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Bidirectional, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report
import warnings

warnings.filterwarnings('ignore')

def create_windows(X, y, window_size=10):
    """
    Reshapes the feature matrix into time-series windows suitable for LSTM input.
    Note: For true time-series, data should be ordered temporally. Assuming data is ordered.
    
    Args:
        X (np.ndarray): The feature matrix (samples, features).
        y (np.ndarray): The labels (samples, ).
        window_size (int): The number of time steps per window.
        
    Returns:
        tuple: Windows of features X_window and corresponding labels y_window.
    """
    print(f"Creating windows of size {window_size} for BiLSTM input...")
    X_window, y_window = [], []
    
    # We step by 1. For large datasets, this might increase memory usage significantly.
    # In practice, for NIDS, you might step by window_size or a smaller stride.
    for i in range(len(X) - window_size + 1):
        X_window.append(X[i:i + window_size])
        y_window.append(y[i + window_size - 1])
        
    return np.array(X_window), np.array(y_window)

def build_bilstm_model(input_shape, num_classes):
    """
    Builds and compiles the BiLSTM Deep Learning Model.
    
    Args:
        input_shape (tuple): The shape of the input window (window_size, num_features).
        num_classes (int): The total number of attack classes.
        
    Returns:
        tf.keras.Model: Compiled Keras model.
    """
    print("Building BiLSTM Model Architecture...")
    model = Sequential([
        Input(shape=input_shape),
        Bidirectional(LSTM(128, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    return model

def plot_training_history(history, save_dir='./plots'):
    """Plots training & validation accuracy and loss curves."""
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('BiLSTM Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('BiLSTM Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'bilstm_training_history.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Saved training history plot to {save_path}")

def train_and_evaluate_bilstm(X_train, y_train, X_test, y_test, label_encoder, window_size=10, save_model_dir='./models'):
    """
    Full pipeline to reshape data, train the BiLSTM model, and evaluate it.
    """
    os.makedirs(save_model_dir, exist_ok=True)
    class_names = [str(cls) for cls in label_encoder.classes_]
    num_classes = len(class_names)
    
    # Reshape Features
    X_train_seq, y_train_seq = create_windows(X_train, y_train, window_size)
    X_test_seq, y_test_seq = create_windows(X_test, y_test, window_size)
    
    input_shape = (X_train_seq.shape[1], X_train_seq.shape[2])
    
    # Build Model
    model = build_bilstm_model(input_shape, num_classes)
    
    # Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    model_path = os.path.join(save_model_dir, 'bilstm_nids.h5')
    checkpoint = ModelCheckpoint(filepath=model_path, monitor='val_loss', save_best_only=True)
    
    print("\n--- Training BiLSTM ---")
    history = model.fit(
        X_train_seq, y_train_seq,
        validation_split=0.1,  # use part of training data for validation
        epochs=20,
        batch_size=256,
        callbacks=[early_stop, checkpoint]
    )
    
    plot_training_history(history)
    
    print("\n--- Evaluating BiLSTM on Test Set ---")
    loss, accuracy = model.evaluate(X_test_seq, y_test_seq, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report (BiLSTM):")
    y_pred_prob = model.predict(X_test_seq)
    y_pred = np.argmax(y_pred_prob, axis=1)
    
    print(classification_report(y_test_seq, y_pred, target_names=class_names))
    
    print(f"Saved BiLSTM model to {model_path}")
    return model, history

if __name__ == "__main__":
    pass
