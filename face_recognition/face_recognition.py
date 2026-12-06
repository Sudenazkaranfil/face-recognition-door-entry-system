"""Recognise faces from a webcam (default), a video file or a single image.

Usage (from the repo root):
    python face_recognition/face_recognition.py                      # webcam 0
    python face_recognition/face_recognition.py --source 1           # another webcam
    python face_recognition/face_recognition.py --source clip.mp4    # video file
    python face_recognition/face_recognition.py --source photo.jpg --save out.jpg

Press q to quit the video window.
"""
import argparse
import os
import sys

import cv2
import numpy as np
from keras_facenet import FaceNet
from mtcnn import MTCNN
from scipy.spatial.distance import cosine

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import EMBEDDINGS_DIR, MAX_COSINE_DISTANCE, load_labels  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def load_known_embeddings(embedding_path: str) -> dict:
    """Load <user_id>.npy files produced by embedding.py."""
    known_embeddings = {}
    for file in os.listdir(embedding_path):
        if file.endswith(".npy"):
            user_id = file.split(".")[0]
            known_embeddings[user_id] = np.load(os.path.join(embedding_path, file), allow_pickle=True)
    return known_embeddings


def annotate_frame(frame, detector, embedder, known_embeddings, user_labels, threshold):
    """Detect faces in one frame, identify them and draw boxes + names on the frame."""
    faces = detector.detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']
        x, y = max(0, x), max(0, y)
        face_img = frame[y:y+h, x:x+w]
        try:
            face_img = cv2.resize(face_img, (160, 160))
        except cv2.error:
            continue

        face_embedding = embedder.embeddings([face_img])[0]

        identity = "Taninmiyor"
        min_dist = threshold  # eşik değer

        for user_id, embeddings in known_embeddings.items():
            for ref_emb in embeddings:
                dist = cosine(face_embedding, ref_emb)
                if dist < min_dist:
                    min_dist = dist
                    identity = user_labels.get(user_id, f"Kullanici {user_id}")

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, identity, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Face recognition with MTCNN + FaceNet.")
    parser.add_argument("--source", default="0",
                        help="webcam index (default 0), a video file or an image file")
    parser.add_argument("--embeddings", default=str(EMBEDDINGS_DIR), help="folder with <user_id>.npy files")
    parser.add_argument("--threshold", type=float, default=MAX_COSINE_DISTANCE,
                        help="max cosine distance for a match (default from .env, 0.6)")
    parser.add_argument("--save", help="image source only: write the annotated image here")
    args = parser.parse_args()

    known_embeddings = load_known_embeddings(args.embeddings)
    user_labels = load_labels()  # ID → name match (labels.json)
    embedder = FaceNet()
    detector = MTCNN()

    if args.source.lower().endswith(IMAGE_EXTENSIONS):
        frame = cv2.imread(args.source)
        if frame is None:
            sys.exit(f"Could not read image: {args.source}")
        frame = annotate_frame(frame, detector, embedder, known_embeddings, user_labels, args.threshold)
        if args.save:
            cv2.imwrite(args.save, frame)
            print(f"Saved {args.save}")
        else:
            cv2.imshow("Face Recognition", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {args.source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = annotate_frame(frame, detector, embedder, known_embeddings, user_labels, args.threshold)
        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
