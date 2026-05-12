"""
model.py uchun testlar.
"""

import pytest
from model import build_emotion_model, compile_model


class TestBuildEmotionModel:
    """build_emotion_model funksiyasi uchun testlar."""

    def test_model_creation(self):
        """Model muvaffaqiyatli yaratilishi kerak."""
        model = build_emotion_model()
        assert model is not None

    def test_input_shape(self):
        """Kirish shape (48, 48, 1) bo'lishi kerak."""
        model = build_emotion_model()
        # Input shape (batch_size, 48, 48, 1) - batch_size None
        assert model.input_shape == (None, 48, 48, 1)

    def test_output_shape(self):
        """Chiqish 7 ta sinf bo'lishi kerak."""
        model = build_emotion_model()
        assert model.output_shape == (None, 7)

    def test_custom_input_shape(self):
        """Boshqa o'lchamlar bilan ham ishlashi kerak."""
        model = build_emotion_model(input_shape=(64, 64, 1), num_classes=10)
        assert model.input_shape == (None, 64, 64, 1)
        assert model.output_shape == (None, 10)

    def test_model_has_layers(self):
        """Model qatlamlari mavjud bo'lishi kerak."""
        model = build_emotion_model()
        assert len(model.layers) > 0

    def test_model_trainable_params(self):
        """Model o'rgatilishi mumkin bo'lgan parametrlarga ega bo'lishi kerak."""
        model = build_emotion_model()
        trainable_params = sum(
            [layer.count_params() for layer in model.layers if layer.trainable]
        )
        assert trainable_params > 0


class TestCompileModel:
    """compile_model funksiyasi uchun testlar."""

    def test_model_compiles(self):
        """Model muvaffaqiyatli kompilyatsiya bo'lishi kerak."""
        model = build_emotion_model()
        compiled = compile_model(model)
        assert compiled is not None

    def test_model_has_optimizer(self):
        """Kompilyatsiyadan keyin optimizer bo'lishi kerak."""
        model = build_emotion_model()
        model = compile_model(model)
        assert model.optimizer is not None