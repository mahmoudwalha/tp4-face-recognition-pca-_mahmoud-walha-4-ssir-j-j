import cv2
import numpy as np
import os


class FaceRecognitionPCA:

    def __init__(self, n_components=30):
        self.n_components = n_components
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.mean = None
        self.eigenvectors = None
        self.projections = []
        self.labels = []

    def detect_face(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return None

        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        return face

    def load_dataset(self, dataset_path):
        X = []
        y = []

        for person in os.listdir(dataset_path):
            person_path = os.path.join(dataset_path, person)

            if not os.path.isdir(person_path):
                continue

            for img_name in os.listdir(person_path):
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path)

                if img is None:
                    continue

                face = self.detect_face(img)

                if face is not None:
                    X.append(face.flatten())
                    y.append(person)

        return np.array(X), y

    def compute_pca(self, X):
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        covariance = np.cov(X_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]

        self.eigenvectors = eigenvectors[:, :self.n_components]

    def project(self, face_vector):
        centered = face_vector - self.mean
        projection = np.dot(centered, self.eigenvectors)
        return projection

    def recognize(self, image_path, threshold=5000):
        img = cv2.imread(image_path)

        if img is None:
            return None, None, "Image not found"

        face = self.detect_face(img)

        if face is None:
            return None, None, "No face detected"

        face_vector = face.flatten()
        test_projection = self.project(face_vector)

        min_dist = float("inf")
        label = None

        for i, train_proj in enumerate(self.projections):
            dist = np.linalg.norm(test_projection - train_proj)

            if dist < min_dist:
                min_dist = dist
                label = self.labels[i]

        decision = "Match" if min_dist < threshold else "No Match"
        return label, min_dist, decision