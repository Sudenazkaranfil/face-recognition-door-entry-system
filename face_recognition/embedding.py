"""Create FaceNet embeddings for every user in the dataset.

Dataset layout: <dataset>/<user_id>/*.jpg  ->  writes <embeddings>/<user_id>.npy

Usage (from the repo root):
    python face_recognition/embedding.py
    python face_recognition/embedding.py --dataset my_faces --out embeddings
"""
import argparse
import os
import sys

import cv2
import numpy as np
from keras_facenet import FaceNet
from mtcnn import MTCNN

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import DATASET_DIR, EMBEDDINGS_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FaceNet embeddings per user.")
    parser.add_argument("--dataset", default=str(DATASET_DIR), help="<dataset>/<user_id>/*.jpg")
    parser.add_argument("--out", default=str(EMBEDDINGS_DIR), help="output folder for <user_id>.npy")
    args = parser.parse_args()

    embedder = FaceNet()
    detector = MTCNN()
    dataset_path, embedding_path = args.dataset, args.out
    os.makedirs(embedding_path, exist_ok=True)

    for person in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person)
        if not os.path.isdir(person_folder):
            continue
        embeddings = []

        for img_name in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            result = detector.detect_faces(img)
            if not result:
                continue
            x, y, w, h = result[0]['box']
            x, y = max(0, x), max(0, y)  # MTCNN can return negative coordinates near the image edge
            face = img[y:y+h, x:x+w]
            face = cv2.resize(face, (160, 160))
            face = np.asarray(face)
            emb = embedder.embeddings([face])[0]
            embeddings.append(emb)

        np.save(os.path.join(embedding_path, f"{person}.npy"), embeddings)
        print(f"{person}: {len(embeddings)} embeddings")


if __name__ == "__main__":
    main()
