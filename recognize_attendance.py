import cv2
import numpy as np
import os
import sqlite3
from datetime import datetime
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity


faces_db = {}
for file in os.listdir("faces"):
    if file.endswith(".npy"):
        name = file.replace(".npy", "")
        faces_db[name] = np.load(os.path.join("faces", file))


conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    name TEXT,
    date TEXT,
    punch_in TEXT,
    punch_out TEXT
)
""")
conn.commit()


cap = cv2.VideoCapture(0)
print("Camera started. Press Q to quit.")

SIMILARITY_THRESHOLD = 0.82   

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        detections = DeepFace.extract_faces(
            img_path=frame,
            detector_backend="retinaface",   
        )

        for face in detections:
            x, y, w, h = (
                face["facial_area"]["x"],
                face["facial_area"]["y"],
                face["facial_area"]["w"],
                face["facial_area"]["h"]
            )

        
            if w < 60 or h < 60:
                continue

            face_img = frame[y:y+h, x:x+w]

            try:
                rep = DeepFace.represent(
                    img_path=face_img,
                    model_name="Facenet",
                    enforce_detection=False
                )[0]["embedding"]
            except:
                continue

            best_match = None
            best_score = -1

            for name, emb in faces_db.items():
                score = cosine_similarity([rep], [emb])[0][0]
                if score > best_score:
                    best_score = score
                    best_match = name


            if best_score >= SIMILARITY_THRESHOLD:
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                cursor.execute(
                    "SELECT * FROM attendance WHERE name=? AND date=?",
                    (best_match, date)
                )
                row = cursor.fetchone()

                if row is None:
                    cursor.execute(
                        "INSERT INTO attendance VALUES (?, ?, ?, ?)",
                        (best_match, date, time, None)
                    )
                    conn.commit()
                    status = "PUNCH IN"
                elif row[3] is None:
                    cursor.execute(
                        "UPDATE attendance SET punch_out=? WHERE name=? AND date=?",
                        (time, best_match, date)
                    )
                    conn.commit()
                    status = "PUNCH OUT"
                else:
                    status = "ALREADY MARKED"

                label = f"{best_match} - {status}"
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

    except Exception as e:
        pass

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
conn.close()
cv2.destroyAllWindows()
