import os
import tkinter as tk
from tkinter import simpledialog

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image, ImageTk
from sklearn.cluster import DBSCAN
from torchvision import transforms

# Define upload and output folders
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "grouped_faces_named"

# DBSCAN hyperparameters
DBSCAN_EPS = 0.4  # cosine distance threshold (= 1 - similarity)
DBSCAN_MIN_SAMPLES = 1  # 1 allows single-image persons to form a cluster

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Initialize device and models
device = torch.device("cpu")
mtcnn = MTCNN(keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# Define image transformation
transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor()])


def get_embedding(face_img):
    """Get the embedding of a face image."""
    img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = resnet(img)
    return emb.squeeze().cpu().numpy()


def detect_faces(image_path):
    """Detect faces in an image and return bounding boxes and the image."""
    img = cv2.imread(image_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb)
    return boxes, img


def prompt_for_name(image_np):
    """Prompt the user for a name associated with the detected face."""
    window = tk.Tk()
    window.withdraw()

    image = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(image)
    img.thumbnail((200, 200))
    tk_img = ImageTk.PhotoImage(img)

    top = tk.Toplevel()
    top.title("Who's this?")

    label = tk.Label(top, image=tk_img)
    label.image = tk_img
    label.pack()

    name = simpledialog.askstring("Input", "Enter name for this person:", parent=top)
    top.destroy()
    window.destroy()
    return name or "Unknown"


def analyze_images():
    """Analyze images in the upload folder, detect faces, and group them."""
    embeddings = []
    sources = []  # (filename, face_index, (x1, y1, x2, y2))

    # Process each image in the upload folder
    for filename in sorted(os.listdir(UPLOAD_FOLDER)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path = os.path.join(UPLOAD_FOLDER, filename)
        boxes, img = detect_faces(path)
        if boxes is None:
            continue

        h, w = img.shape[:2]

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(b) for b in box]
            # Clamp coordinates to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face = img[y1:y2, x1:x2]
            if face.size == 0:
                continue

            emb = get_embedding(face)
            embeddings.append(emb)
            sources.append((filename, i, (x1, y1, x2, y2)))

    if not embeddings:
        print("No faces found.")
        return

    # Perform clustering on the embeddings
    clustering = DBSCAN(
        eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, metric="cosine"
    ).fit(embeddings)
    labels = clustering.labels_

    label_to_name = {}

    # Save faces to respective folders based on clustering
    for idx, label in enumerate(labels):
        filename, i, (x1, y1, x2, y2) = sources[idx]

        # Reload face from disk instead of keeping all in memory
        img = cv2.imread(os.path.join(UPLOAD_FOLDER, filename))
        face = img[y1:y2, x1:x2]

        # Handle noise points from DBSCAN (label == -1)
        if label == -1:
            person_name = f"unknown_{idx}"
        else:
            if label not in label_to_name:
                label_to_name[label] = prompt_for_name(face)
            person_name = label_to_name[label]

        person_folder = os.path.join(OUTPUT_FOLDER, person_name)
        os.makedirs(person_folder, exist_ok=True)

        out_path = os.path.join(person_folder, f"{filename}_face{i}.jpg")
        cv2.imwrite(out_path, face)
        print(f"Saved to {out_path}")

    print("\nDone! Grouped and named all detected individuals.")


if __name__ == "__main__":
    analyze_images()
