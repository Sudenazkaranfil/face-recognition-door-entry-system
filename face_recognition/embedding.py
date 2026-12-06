from keras_facenet import FaceNet
from mtcnn import MTCNN
import numpy as np
import cv2
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import DATASET_DIR, EMBEDDINGS_DIR  # noqa: E402

embedder = FaceNet()
detector = MTCNN()

dataset_path = str(DATASET_DIR)  # <dataset>/<user_id>/*.jpg
embedding_path = str(EMBEDDINGS_DIR)
if not os.path.exists(embedding_path):
    os.makedirs(embedding_path)

for person in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person)
    embeddings = []

    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path)
        result = detector.detect_faces(img)
        if not result:
            continue
        x, y, w, h = result[0]['box']
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, (160, 160))
        face = np.asarray(face)
        emb = embedder.embeddings([face])[0]
        embeddings.append(emb)

    np.save(os.path.join(embedding_path, f"{person}.npy"), embeddings)
