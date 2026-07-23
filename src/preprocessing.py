"""
Rasm preprocessing funksiyalari.
Train va inference (predict) uchun ishlatiladi.
"""

import cv2
import numpy as np

# FER2013 sinflari (alifbo tartibida, papka nomlariga mos)
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Rasm o'lchami (FER2013 standarti)
IMG_SIZE = 48

# Yuklangan cascade'larni keshlab qo'yamiz - har kadrda XML faylni
# qaytadan o'qish real-time videoni sekinlashtiradi va "qotib qolish"ga olib keladi
_CASCADE_CACHE = {}


def _get_cascade(cascade_path):
    """Haar cascade klassifikatorini bir marta yuklaydi va keshdan qaytaradi."""
    if cascade_path not in _CASCADE_CACHE:
        _CASCADE_CACHE[cascade_path] = cv2.CascadeClassifier(cascade_path)
    return _CASCADE_CACHE[cascade_path]


def preprocess_face(face_img):
    """
    Bitta yuz rasmini modelga kirish uchun tayyorlaydi.

    Args:
        face_img: numpy array (BGR yoki grayscale rasm)

    Returns:
        Tayyorlangan rasm: shape (1, 48, 48, 1), qiymatlar [0, 1] oralig'ida
    """
    # Agar rangli bo'lsa, grayscale'ga aylantirish
    if len(face_img.shape) == 3:
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # 48x48 o'lchamga keltirish
    face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))

    # Normalizatsiya: [0, 255] -> [0, 1]
    face_img = face_img.astype('float32') / 255.0

    # Shape: (48, 48) -> (1, 48, 48, 1)
    # 1-o'lcham: batch, oxirgisi: kanal
    face_img = np.expand_dims(face_img, axis=-1)  # (48, 48, 1)
    face_img = np.expand_dims(face_img, axis=0)  # (1, 48, 48, 1)

    return face_img


def detect_faces(frame, cascade_path=None):
    """
    Rasmda yuzlarni topadi (OpenCV Haar Cascade orqali).

    Args:
        frame: BGR rasm (webcam'dan)
        cascade_path: Haar cascade XML fayl yo'li. None bo'lsa, OpenCV ichidagisi ishlatiladi.

    Returns:
        Yuzlar ro'yxati: [(x, y, w, h), ...]
    """
    if cascade_path is None:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

    face_cascade = _get_cascade(cascade_path)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    return faces


def get_label_from_prediction(prediction):
    """
    Model bashoratidan sinf nomini va ishonchni qaytaradi.

    Args:
        prediction: model.predict() natijasi, shape (1, 7)

    Returns:
        (label_name, confidence): masalan ('happy', 0.87)
    """
    class_idx = np.argmax(prediction[0])
    confidence = float(prediction[0][class_idx])
    label = EMOTION_LABELS[class_idx]
    return label, confidence


if __name__ == "__main__":
    # Test: tasodifiy rasm bilan sinash
    test_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    processed = preprocess_face(test_img)
    print(f"Input shape: {test_img.shape}")
    print(f"Output shape: {processed.shape}")
    print(f"Qiymatlar oralig'i: [{processed.min():.3f}, {processed.max():.3f}]")
    print(f"Sinflar: {EMOTION_LABELS}")