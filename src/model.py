"""
CNN model arxitekturasi - FER2013 emotion detection uchun.
Kirish: 48x48 grayscale rasm
Chiqish: 7 ta sinf (angry, disgust, fear, happy, neutral, sad, surprise)
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dropout, Flatten, Dense, BatchNormalization
)


def build_emotion_model(input_shape=(48, 48, 1), num_classes=7):
    """
    Emotion detection uchun CNN model quradi.

    Args:
        input_shape: Rasm o'lchami (balandlik, kenglik, kanallar)
        num_classes: Sinflar soni (FER2013 uchun 7 ta)

    Returns:
        Kompilyatsiya qilinmagan Keras Sequential modeli
    """
    model = Sequential([
        # 1-blok: Conv + Conv + Pool
        Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # 2-blok
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # 3-blok
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # To'liq bog'langan qatlamlar
        Flatten(),
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    return model


def compile_model(model, learning_rate=0.001):
    """Modelni o'qitishga tayyorlaydi (optimizer, loss, metrics)."""
    from tensorflow.keras.optimizers import Adam

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


if __name__ == "__main__":
    # Test: model to'g'ri yaratiladimi?
    model = build_emotion_model()
    model = compile_model(model)
    model.summary()