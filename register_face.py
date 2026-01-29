import cv2
import numpy as np
from deepface import DeepFace
import os

name = input("Enter your name: ").strip()

os.makedirs("faces", exist_ok=True)

cap = cv2.VideoCapture(0)

print("Camera started. Look straight. Press S to save face, Q to quit.")

embeddings = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        faces = DeepFace.extract_faces(
            img_path=frame,
            detector_backend="opencv",
            enforce_detection=False
        )

        if len(faces) > 0:
            face = faces[0]
            x, y, w, h = (
                face["facial_area"]["x"],
                face["facial_area"]["y"],
                face["facial_area"]["w"],
                face["facial_area"]["h"]
            )

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Press S to Register", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    except:
        pass

    cv2.imshow("Face Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        try:
            embedding = DeepFace.represent(
                img_path=frame,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            embeddings.append(embedding)
            print(f"Captured sample {len(embeddings)}")

            if len(embeddings) == 10:
                avg_embedding = np.mean(embeddings, axis=0)
                np.save(f"faces/{name}.npy", avg_embedding)
                print("Face registered successfully ✅")
                break

        except:
            print("Face not clear, try again")

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
