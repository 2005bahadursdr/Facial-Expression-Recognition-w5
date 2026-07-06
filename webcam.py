import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# Emotion dictionary based on FER2013 labels
emotion_dict = {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy", 4: "Sad", 5: "Surprise", 6: "Neutral"}
short_emotions = {0: "Ang", 1: "Dis", 2: "Fea", 3: "Hap", 4: "Sad", 5: "Sur", 6: "Neu"}

# Colors for each emotion (B, G, R)
emotion_colors = {
    0: (0, 0, 255),    # Angry (Red)
    1: (0, 255, 0),    # Disgust (Green)
    2: (255, 0, 0),    # Fear (Blue)
    3: (0, 255, 255),  # Happy (Yellow)
    4: (255, 255, 0),  # Sad (Cyan)
    5: (255, 0, 255),  # Surprise (Magenta)
    6: (255, 255, 255) # Neutral (White)
}

# Load the trained model
model_path = 'models/emotion_model.h5'
if not os.path.exists(model_path):
    print(f"Error: Model not found at {model_path}. Please run train.py first.")
    exit(1)

print("Loading model...")
model = load_model(model_path)

# Load Haar Cascade
cascade_path = 'haarcascade_frontalface_default.xml'
if not os.path.exists(cascade_path):
    print(f"Error: Haar cascade not found at {cascade_path}.")
    exit(1)
    
face_cascade = cv2.CascadeClassifier(cascade_path)

# Start webcam
print("Starting webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit(1)

# Full screen or larger window size is nice, but we'll stick to default frame size.
while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
    
    for (x, y, w, h) in faces:
        # 1. Draw Bounding Box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Crop the face region
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        
        # Normalize and reshape
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=-1) 
        roi = np.expand_dims(roi, axis=0)  
        
        # Predict emotion
        prediction = model.predict(roi, verbose=0)
        maxindex = int(np.argmax(prediction))
        confidence = prediction[0][maxindex] * 100
        
        # 2. Draw Top Label (Filled Green Rectangle + White Text)
        label = f"{emotion_dict[maxindex]}: {confidence:.1f}%"
        # We make the background rectangle height around 30 pixels
        cv2.rectangle(frame, (x, y - 30), (x + w, y), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, label, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 3. Draw Side Probability Bars
        bar_x = x + w + 10
        bar_start_y = y
        
        for i in range(7):
            bar_y = bar_start_y + (i * 25) # 25 pixels spacing per bar
            prob = prediction[0][i]
            
            # Dark gray background for the bar
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 120, bar_y + 20), (50, 50, 50), -1)
            
            # Filled colored bar
            prob_width = int(120 * prob)
            color = emotion_colors[i]
                
            if prob_width > 0:
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + prob_width, bar_y + 20), color, -1)
                
            # Text over the bar
            bar_text = f"{short_emotions[i]} {prob*100:.0f}%"
            cv2.putText(frame, bar_text, (bar_x + 5, bar_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Show the frame
    cv2.imshow('Live Webcam Emotion Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
cap.release()
cv2.destroyAllWindows()
