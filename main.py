import cv2
import os
import csv
import time
import numpy as np

# Configuration
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
CAMERA_INDEX = 0

def detect_full_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(150, 150))
    return [(x, y, w, h) for (x, y, w, h) in faces if 0.7 < (w/h) < 1.3]

def is_duplicate_student(name, new_face):
    existing_files = os.listdir(KNOWN_FACES_DIR)
    if name.lower() in {f.split('_')[0].lower() for f in existing_files}:
        return True
    
    for f in existing_files:
        existing_img = cv2.imread(os.path.join(KNOWN_FACES_DIR, f), 0)
        if existing_img is None:
            continue
        hist_diff = cv2.compareHist(
            cv2.calcHist([existing_img], [0], None, [256], [0,256]),
            cv2.calcHist([new_face], [0], None, [256], [0,256]),
            cv2.HISTCMP_CORREL
        )
        if hist_diff > 0.8:
            return True
    return False

def register_student():
    name = input("Enter student name: ").strip()
    if not name:
        print("Invalid name!")
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Camera error!")
        return

    sample_count = 0
    while sample_count < 20:
        ret, frame = cap.read()
        if not ret:
            continue
            
        faces = detect_full_face(frame)
        if len(faces) == 0:
            print("No valid face detected! Center your face in frame")
            continue
            
        # Take first detected face
        x, y, w, h = faces[0]
        face_roi = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        
        # Check duplicates
        if sample_count == 0 and is_duplicate_student(name, face_roi):
            print("Duplicate student detected! Registration aborted.")
            break
            
        # Save sample
        cv2.imwrite(f"{KNOWN_FACES_DIR}/{name}_{int(time.time())}.jpg", face_roi)
        sample_count += 1
        print(f"Saved sample {sample_count}/20")
        
        # Visual feedback
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, f"Registering: {name}", (10,30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow('Registration', frame)
        
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def take_attendance():
    # Load known faces
    known_faces = []
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            name = filename.split('_')[0]
            img_path = os.path.join(KNOWN_FACES_DIR, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                hist = cv2.calcHist([img], [0], None, [256], [0, 256])
                known_faces.append( (name, hist) )
    
    if not known_faces:
        print("No registered faces found!")
        return
    
    present_students = set()
    file_exists = os.path.isfile(ATTENDANCE_FILE)
    
    with open(ATTENDANCE_FILE, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(['Name', 'Timestamp'])
        
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print("Error opening camera")
            return
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                faces = detect_full_face(frame)
                current_names = []
                
                for (x, y, w, h) in faces:
                    face_roi = frame[y:y+h, x:x+w]
                    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    current_hist = cv2.calcHist([gray_face], [0], None, [256], [0, 256])
                    
                    best_match = "Unknown"
                    max_corr = -1
                    
                    for (name, known_hist) in known_faces:
                        corr = cv2.compareHist(current_hist, known_hist, cv2.HISTCMP_CORREL)
                        if corr > max_corr:
                            max_corr = corr
                            best_match = name
                    
                    if max_corr > 0.8:
                        current_names.append(best_match)
                    else:
                        current_names.append("Unknown")
                    
                    # Draw rectangle and label
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label = best_match if max_corr > 0.8 else "Unknown"
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Update attendance
                for name in current_names:
                    if name != "Unknown" and name not in present_students:
                        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                        writer.writerow([name, timestamp])
                        present_students.add(name)
                        print(f"Marked {name} as present at {timestamp}")
                
                cv2.imshow('Attendance', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    while True:
        print("\n1. Register Student")
        print("2. Take Attendance")
        print("3. Exit")
        choice = input("Enter choice: ").strip()
        
        if choice == '1':
            register_student()
        elif choice == '2':
            take_attendance()
        elif choice == '3':
            break
        else:
            print("Invalid choice!")