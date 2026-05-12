"""
preprocessing.py funksiyalari uchun testlar.
"""

import numpy as np
import pytest
from preprocessing import (
    preprocess_face,
    get_label_from_prediction,
    EMOTION_LABELS,
    IMG_SIZE
)


class TestPreprocessFace:
    """preprocess_face funksiyasi uchun testlar."""

    def test_output_shape(self):
        """Chiqish shape (1, 48, 48, 1) bo'lishi kerak."""
        # Tasodifiy rangli rasm
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_face(test_img)

        assert result.shape == (1, IMG_SIZE, IMG_SIZE, 1), \
            f"Kutilgan shape (1, 48, 48, 1), olingan {result.shape}"

    def test_output_normalized(self):
        """Qiymatlar [0, 1] oralig'ida bo'lishi kerak."""
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_face(test_img)

        assert result.min() >= 0.0, "Minimal qiymat 0 dan kichik bo'lmasligi kerak"
        assert result.max() <= 1.0, "Maksimal qiymat 1 dan katta bo'lmasligi kerak"

    def test_grayscale_input(self):
        """Grayscale rasm ham qabul qilinishi kerak."""
        test_img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = preprocess_face(test_img)

        assert result.shape == (1, IMG_SIZE, IMG_SIZE, 1)

    def test_small_image(self):
        """Kichik rasm ham to'g'ri ishlanishi kerak."""
        test_img = np.random.randint(0, 255, (20, 20, 3), dtype=np.uint8)
        result = preprocess_face(test_img)

        assert result.shape == (1, IMG_SIZE, IMG_SIZE, 1)

    def test_dtype(self):
        """Chiqish tipi float32 bo'lishi kerak."""
        test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_face(test_img)

        assert result.dtype == np.float32


class TestEmotionLabels:
    """EMOTION_LABELS uchun testlar."""

    def test_seven_classes(self):
        """7 ta sinf bo'lishi kerak (FER2013 standarti)."""
        assert len(EMOTION_LABELS) == 7

    def test_alphabetical_order(self):
        """Sinflar alifbo tartibida bo'lishi kerak (Keras flow_from_directory uchun muhim)."""
        assert EMOTION_LABELS == sorted(EMOTION_LABELS)

    def test_expected_emotions(self):
        """Kutilgan kayfiyatlar borligini tekshirish."""
        expected = {'angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'}
        assert set(EMOTION_LABELS) == expected


class TestGetLabelFromPrediction:
    """get_label_from_prediction funksiyasi uchun testlar."""

    def test_returns_correct_label(self):
        """Eng yuqori ehtimollikdagi sinf nomini qaytarishi kerak."""
        # 3-indeks (happy) eng yuqori
        prediction = np.array([[0.1, 0.05, 0.1, 0.6, 0.05, 0.05, 0.05]])
        label, confidence = get_label_from_prediction(prediction)

        assert label == 'happy'
        assert confidence == pytest.approx(0.6, abs=0.01)

    def test_confidence_in_range(self):
        """Confidence [0, 1] oralig'ida bo'lishi kerak."""
        prediction = np.array([[0.14, 0.14, 0.14, 0.16, 0.14, 0.14, 0.14]])
        label, confidence = get_label_from_prediction(prediction)

        assert 0.0 <= confidence <= 1.0

    def test_all_classes_returnable(self):
        """Har bir sinfni qaytara olishi kerak."""
        for i, expected_label in enumerate(EMOTION_LABELS):
            # i-indeksda eng yuqori ehtimollik
            prediction = np.zeros((1, 7))
            prediction[0, i] = 0.9
            prediction[0, (i + 1) % 7] = 0.1

            label, _ = get_label_from_prediction(prediction)
            assert label == expected_label, \
                f"i={i} uchun kutilgan {expected_label}, olingan {label}"