"""
Real-time emotion detection - webcam orqali.
Model arxitekturasini src/model.py'dan quradi va o'rgangan weights'ni yuklaydi.

Foydalanish:
    python src/predict.py                    # webcam
    python src/predict.py --image path.jpg   # bitta rasm
    python src/predict.py --skip 0           # har kadrda bashorat (sekinroq, aniqroq)
"""

import argparse
import os
import sys
import time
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

# Har bir kayfiyat uchun rang (BGR formatda - OpenCV standarti), zamonaviy palitra
EMOTION_COLORS = {
    'angry':    (60, 60, 235),    # qizil
    'disgust':  (86, 168, 76),    # yashil
    'fear':     (196, 90, 155),   # binafsha
    'happy':    (0, 210, 255),    # sariq/oltin
    'neutral':  (190, 190, 190),  # kulrang
    'sad':      (232, 149, 52),   # ko'k
    'surprise': (0, 149, 255),    # to'q sariq
}

WINDOW_TITLE = "Emotion Detection"

# Yuqoridagi HUD panelining balandligi - yorliq shu zonaga tushib qolmasligi uchun
HUD_TOP_MARGIN = 50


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

    print("Model tayyor!")
    return model


def predict_emotion(model, face_img):
    """Yuz rasmidan kayfiyatni bashorat qiladi."""
    processed = preprocess_face(face_img)
    prediction = model.predict(processed, verbose=0)
    return get_label_from_prediction(prediction)


def _draw_transparent_rect(frame, pt1, pt2, color, alpha=0.65):
    """Yarim shaffof to'ldirilgan to'rtburchak chizadi (zamonaviy panel ko'rinishi uchun)."""
    x1, y1 = pt1
    x2, y2 = pt2
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, frame.shape[1]), min(y2, frame.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def _draw_corner_box(frame, x, y, w, h, color, thickness=2):
    """To'liq to'rtburchak o'rniga zamonaviy 'burchak-qavs' uslubidagi ramka chizadi."""
    corner_len = max(14, min(w, h) // 4)
    x2, y2 = x + w, y + h

    # Nozik ichki kontur (chuqurlik hissi uchun)
    cv2.rectangle(frame, (x, y), (x2, y2), color, 1, cv2.LINE_AA)

    for (cx, cy, dx, dy) in [(x, y, 1, 1), (x2, y, -1, 1), (x, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, thickness, cv2.LINE_AA)


def draw_face_with_emotion(frame, x, y, w, h, label, confidence):
    """Yuz atrofiga zamonaviy ramka, kayfiyat yorlig'i va ishonch chizig'ini chizadi."""
    color = EMOTION_COLORS.get(label, (255, 255, 255))

    _draw_corner_box(frame, x, y, w, h, color)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    text = f"{label.upper()}  {confidence * 100:.0f}%"
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, 1)

    pad = 8
    bar_h = 4
    panel_w = max(text_w + pad * 2, w)
    panel_h = text_h + baseline + bar_h + pad * 2 + 4

    panel_x1, panel_x2 = x, x + panel_w
    panel_y2 = y - 6
    panel_y1 = panel_y2 - panel_h
    if panel_y1 < HUD_TOP_MARGIN:
        # Yuz ekran tepasiga (yoki HUD paneliga) yaqin bo'lsa, yorliqni pastga tushiramiz
        panel_y1 = y + h + 6
        panel_y2 = panel_y1 + panel_h

    _draw_transparent_rect(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), color, alpha=0.75)

    text_pos = (panel_x1 + pad, panel_y1 + pad + text_h)
    cv2.putText(frame, text, text_pos, font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    # Ishonch darajasi progress-bar
    bar_x1, bar_x2 = panel_x1 + pad, panel_x2 - pad
    bar_y = text_pos[1] + baseline + 4
    if bar_x2 > bar_x1:
        cv2.rectangle(frame, (bar_x1, bar_y), (bar_x2, bar_y + bar_h), (255, 255, 255), 1, cv2.LINE_AA)
        fill_x2 = bar_x1 + int((bar_x2 - bar_x1) * min(max(confidence, 0.0), 1.0))
        if fill_x2 > bar_x1:
            cv2.rectangle(frame, (bar_x1, bar_y), (fill_x2, bar_y + bar_h), color, -1)


def draw_hud(frame, fps=None, num_faces=0, footer_text="Chiqish uchun 'Q'"):
    """Ekran tepasi/pastiga sarlavha, FPS va yordam matnini chizadi."""
    h, w = frame.shape[:2]

    _draw_transparent_rect(frame, (0, 0), (w, 42), (30, 30, 30), alpha=0.6)
    cv2.putText(frame, WINDOW_TITLE, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    right_text = f"Yuzlar: {num_faces}"
    if fps is not None:
        right_text += f"   |   FPS: {fps:.0f}"
    (rt_w, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(frame, right_text, (w - rt_w - 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 120), 2, cv2.LINE_AA)

    if footer_text:
        _draw_transparent_rect(frame, (0, h - 32), (w, h), (30, 30, 30), alpha=0.6)
        cv2.putText(frame, footer_text, (14, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)


def run_webcam(model, skip_frames=2):
    """
    Webcam orqali real-time emotion detection.

    Args:
        model: yuklangan Keras modeli
        skip_frames: har (skip_frames + 1)-kadrda bittasida yuz qayta aniqlanadi va
            bashorat qilinadi (0 = har kadrda). Katta qiymat -> tezroq/silliqroq,
            lekin natija kamroq yangilanadi. Bu "qotib qolish" hissini kamaytiradi.
    """
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("XATO: Webcam ochilmadi!")
        return

    print("\n=== Real-time Emotion Detection ===")
    print("Chiqish uchun 'q' tugmasini bosing\n")

    step = max(1, skip_frames + 1)
    frame_count = 0
    cached_results = []  # [(x, y, w, h, label, confidence), ...]

    prev_time = time.time()
    fps = 0.0

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Kadr o'qilmadi!")
            break

        if frame_count % step == 0:
            faces = detect_faces(frame)
            cached_results = []
            for (x, y, w, h) in faces:
                face_roi = frame[y:y + h, x:x + w]
                if face_roi.size == 0:
                    continue
                label, confidence = predict_emotion(model, face_roi)
                cached_results.append((x, y, w, h, label, confidence))

        for (x, y, w, h, label, confidence) in cached_results:
            draw_face_with_emotion(frame, x, y, w, h, label, confidence)

        now = time.time()
        instant_fps = 1.0 / max(now - prev_time, 1e-6)
        fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1
        prev_time = now

        draw_hud(frame, fps=fps, num_faces=len(cached_results))

        cv2.imshow(WINDOW_TITLE, frame)

        frame_count += 1

        # 'q' bosilsa - chiqish
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam yopildi.")


def run_image(model, image_path, output_path='output.jpg'):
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

    draw_hud(frame, fps=None, num_faces=len(faces), footer_text="Chiqish uchun istalgan tugma")

    cv2.imwrite(output_path, frame)
    print(f"\nNatija saqlandi: {output_path}")

    cv2.imshow(WINDOW_TITLE, frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Emotion Detection')
    parser.add_argument('--image', type=str, default=None,
                        help='Rasm yo\'li (webcam o\'rniga)')
    parser.add_argument('--output', type=str, default='output.jpg',
                        help='(--image bilan) natija rasm saqlanadigan yo\'l')
    parser.add_argument('--weights', type=str, default=WEIGHTS_PATH,
                        help='Weights fayli yo\'li')
    parser.add_argument('--skip', type=int, default=2,
                        help='Webcam rejimida har nechta kadrda bittasida bashorat qilinsin '
                             '(0 = har kadrda, standart: 2 - tezroq va silliqroq)')
    args = parser.parse_args()

    # Modelni yuklash
    model = load_emotion_model(args.weights)

    # Rejim tanlash
    if args.image:
        run_image(model, args.image, output_path=args.output)
    else:
        run_webcam(model, skip_frames=args.skip)


if __name__ == "__main__":
    main()
