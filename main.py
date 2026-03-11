from face_recognition_pca import FaceRecognitionPCA

model = FaceRecognitionPCA(n_components=30)

X, y = model.load_dataset("dataset")

if len(X) == 0:
    print("Aucune image valide dans le dataset.")
else:
    model.compute_pca(X)

    for i in range(len(X)):
        proj = model.project(X[i])
        model.projections.append(proj)

    model.labels = y

    label, dist, decision = model.recognize("test.jpg")

    print("Identity:", label)
    print("Distance:", dist)
    print("Decision:", decision)