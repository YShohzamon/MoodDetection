"""
Real-time emotion detection - webcam orqali.
Model arxitekturasini src/model.py'dan quradi va o'rgangan weights'ni yuklaydi.

Foydalanish:
    python src/predict.py                    # webcam
    python src/predict.py --image path.jpg   # bitta rasm
"""

import argparse
import os
import sys
import cv2
import numpy as np

# src papkasini Python path'ga qo'shish (lokal importlar uchun)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_face, detect_faces, get_label_from_prediction, EMOTION_LABELS
from model import build_emotion_model, compile_model


# Weights fayli yo'li
WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'models', 'emotion.weights.h5'
)

# Har bir kayfiyat uchun rang (BGR formatda - OpenCV standarti)
EMOTION_COLORS = {
    'angry':    (0, 0, 255),      # qizil
    'disgust':  (0, 128, 0),      # to'q yashil
    'fear':     (128, 0, 128),    # binafsha
    'happy':    (0, 255, 255),    # sariq
    'neutral':  (200, 200, 200),  # kulrang
    'sad':      (255, 0, 0),      # ko'k
    'surprise': (0, 165, 255),    # to'q sariq
}


def load_emotion_model(weights_path=WEIGHTS_PATH):
    """
    Model arxitekturasini quradi va o'rgangan weights'ni yuklaydi.
    Bu usul Keras versiyalari mosligi muammosini hal qiladi.
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Weights topilmadi: {weights_path}\n"
            f"Avval Colab'da modelni o'qitib, emotion.weights.h5 ni models/ papkaga qo'ying."
        )

    print("Model arxitekturasi qurilmoqda...")
    model = build_emotion_model()
    model = compile_model(model)

    print(f"Weights yuklanmoqda: {weights_path}")
    model.load_weights(weights_path)

    print("✅ Model tayyor!")
    return model


def predict_emotion(model, face_img):
    """Yuz rasmidan kayfiyatni bashorat qiladi."""
    processed = preprocess_face(face_img)
    prediction = model.predict(processed, verbose=0)
    return get_label_from_prediction(prediction)


def draw_face_with_emotion(frame, x, y, w, h, label, confidence):
    """Yuz atrofiga ramka va kayfiyat yozuvini chizadi."""
    color = EMOTION_COLORS.get(label, (255, 255, 255))

    # Yuz atrofidagi ramka
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    # Matn
    text = f"{label}: {confidence * 100:.1f}%"

    # Matn uchun fon
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), color, -1)

    # Matnning o'zi
    cv2.putText(frame, text, (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def run_webcam(model):
    """Webcam orqali real-time emotion detection."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("XATO: Webcam ochilmadi!")
        return

    print("\n=== Real-time Emotion Detection ===")
    print("Chiqish uchun 'q' tugmasini bosing\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kadr o'qilmadi!")
            break

        # Yuzlarni topish
        faces = detect_faces(frame)

        # Har bir yuz uchun kayfiyatni aniqlash
        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]

            if face_roi.size == 0:
                continue

            label, confidence = predict_emotion(model, face_roi)
            draw_face_with_emotion(frame, x, y, w, h, label, confidence)

        # Yuzlar soni
        cv2.putText(frame, f"Yuzlar: {len(faces)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow('Emotion Detection - Chiqish uchun Q', frame)

        # 'q' bosilsa - chiqish
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam yopildi.")


def run_image(model, image_path):
    """Bitta rasm bilan ishlash."""
    if not os.path.exists(image_path):
        print(f"Rasm topilmadi: {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Rasmni o'qib bo'lmadi: {image_path}")
        return

    faces = detect_faces(frame)
    print(f"Topilgan yuzlar soni: {len(faces)}")

    for i, (x, y, w, h) in enumerate(faces):
        face_roi = frame[y:y + h, x:x + w]
        label, confidence = predict_emotion(model, face_roi)
        print(f"  Yuz {i + 1}: {label} ({confidence * 100:.1f}%)")
        draw_face_with_emotion(frame, x, y, w, h, label, confidence)

    # Natijani saqlash va ko'rsatish
    output_path = 'output.jpg'
    cv2.imwrite(output_path, frame)
    print(f"\nNatija saqlandi: {output_path}")

    cv2.imshow('Natija - Chiqish uchun istalgan tugmani bosing', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Emotion Detection')
    parser.add_argument('--image', type=str, default=None,
                        help='Rasm yo\'li (webcam o\'rniga)')
    parser.add_argument('--weights', type=str, default=WEIGHTS_PATH,
                        help='Weights fayli yo\'li')
    args = parser.parse_args()

    # Modelni yuklash
    model = load_emotion_model(args.weights)

    # Rejim tanlash
    if args.image:
        run_image(model, args.image)
    else:
        run_webcam(model)


if __name__ == "__main__":
    main()