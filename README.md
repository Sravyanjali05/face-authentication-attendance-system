Face Authentication Attendance System
Overview

This project implements a real-time face authentication–based attendance system using computer vision and deep learning. The system registers users’ faces, identifies them using a live camera feed, and marks attendance with punch-in and punch-out functionality.

Features

Real-time face registration using webcam

Face recognition using deep learning embeddings

Automatic punch-in and punch-out tracking

Multi-user support

SQLite-based local attendance database

Basic spoof prevention using strict similarity thresholds

Works under varying lighting conditions

Technologies Used

Python 3.11

OpenCV

DeepFace (FaceNet model)

SQLite

NumPy

scikit-learn

System Architecture

Face is captured using a live camera feed

Face detection is performed to locate faces

Detected face regions are cropped

Face embeddings are generated using FaceNet

Embeddings are compared using cosine similarity

Attendance is marked based on recognition result

Model and Approach Used

Face Detection: DeepFace face detector (RetinaFace / OpenCV backend)

Face Recognition Model: FaceNet

Similarity Metric: Cosine similarity

Thresholding: Strict similarity threshold (0.82) to reduce false positives

Training Process

No custom model training is performed.

The system uses a pre-trained FaceNet model. During face registration:

Multiple face frames are captured

An average embedding is stored per user

These embeddings act as reference data for recognition

Accuracy Expectations

High accuracy for registered users under normal lighting

Robust to moderate lighting variations

Reduced false positives due to strict similarity threshold

Performance depends on camera quality and face positioning

Known Failure Cases / Limitations

Recognition accuracy may drop when faces are extremely close together

Very poor lighting can affect detection quality

Basic spoof prevention does not fully block high-quality video attacks

Designed for small to medium user groups

How to Run the Project
### Privacy Note
Face embedding files (`.npy`) are not included in this repository for privacy reasons.  
Users can generate their own face embeddings locally by running `register_face.py`.

1. Register a Face
python register_face.py

2. Run Attendance System
python recognize_attendance.py

Attendance Logic

First successful recognition → Punch-In

Second recognition on same day → Punch-Out

Further attempts → Already Marked

face-auth-attendance-system/
│
├── register_face.py
├── recognize_attendance.py
├── README.md
├── requirements.txt
├── faces/
│   └── .gitkeep


Unknown faces are not recorded

Conclusion

This project demonstrates a practical implementation of a face authentication–based attendance system using real-time computer vision techniques. The system prioritizes reliability, accuracy, and simplicity, making it suitable for academic and small-scale real-world use.
