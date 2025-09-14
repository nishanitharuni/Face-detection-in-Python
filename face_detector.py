import cv2
import numpy as np
import time
import os
from datetime import datetime

class FaceDetector:
    def __init__(self, classifier_type='haar'):
        """
        Initialize face detector with specified classifier type.
        
        Args:
            classifier_type (str): 'haar' or 'lbp'
        """
        self.classifier_type = classifier_type
        self.face_cascade = None
        self.eye_cascade = None
        self.smile_cascade = None
        self.load_classifiers()
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        
    def load_classifiers(self):
        """Load the appropriate cascade classifiers."""
        if self.classifier_type == 'haar':
            # Haar cascade classifiers
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        elif self.classifier_type == 'lbp':
            # Try to load LBP cascade classifier, fallback to Haar if not available
            lbp_path = cv2.data.haarcascades + 'lbpcascade_frontalface.xml'
            self.face_cascade = cv2.CascadeClassifier(lbp_path)
            
            # If LBP fails to load, use Haar as fallback
            if self.face_cascade.empty():
                print(f"Warning: LBP classifier not available, using Haar instead")
                self.classifier_type = 'haar'
                self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            
            # Use Haar for eyes and smiles (LBP doesn't have these)
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            self.smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        # Verify classifiers loaded successfully
        if self.face_cascade.empty():
            raise ValueError(f"Failed to load face cascade classifier")
    
    def detect_faces(self, frame, detect_eyes=False, detect_smiles=False):
        """
        Detect faces in the given frame.
        
        Args:
            frame: Input frame
            detect_eyes (bool): Whether to detect eyes
            detect_smiles (bool): Whether to detect smiles
            
        Returns:
            tuple: (frame_with_detections, face_count)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Draw rectangles around faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Region of interest for eyes and smiles
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            
            # Detect eyes
            if detect_eyes and not self.eye_cascade.empty():
                eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 3)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            
            # Detect smiles
            if detect_smiles and not self.smile_cascade.empty():
                smiles = self.smile_cascade.detectMultiScale(roi_gray, 1.7, 22)
                for (sx, sy, sw, sh) in smiles:
                    cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (0, 0, 255), 2)
        
        return frame, len(faces)
    
    def update_fps(self):
        """Update FPS counter."""
        self.frame_count += 1
        if self.frame_count % 30 == 0:  # Update every 30 frames
            current_time = time.time()
            self.fps = 30 / (current_time - self.start_time)
            self.start_time = current_time
    
    def save_snapshot(self, frame, face_count):
        """
        Save a snapshot of the current frame with detected faces.
        
        Args:
            frame: Frame to save
            face_count: Number of faces detected
        """
        if not os.path.exists('snapshots'):
            os.makedirs('snapshots')
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/face_detection_{self.classifier_type}_{timestamp}_{face_count}faces.jpg"
        cv2.imwrite(filename, frame)
        print(f"Snapshot saved: {filename}")

def main():
    """Main function to run face detection."""
    print("Face Detection Application")
    print("=" * 40)
    print("Controls:")
    print("  'h' - Switch to Haar classifier")
    print("  'l' - Switch to LBP classifier")
    print("  'e' - Toggle eye detection")
    print("  's' - Toggle smile detection")
    print("  'c' - Take snapshot")
    print("  'q' - Quit")
    print("=" * 40)
    
    # Initialize detector
    detector = FaceDetector('haar')
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Settings
    detect_eyes = False
    detect_smiles = False
    
    print(f"Starting with {detector.classifier_type.upper()} classifier...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Detect faces
        frame_with_detections, face_count = detector.detect_faces(
            frame, detect_eyes, detect_smiles
        )
        
        # Update FPS
        detector.update_fps()
        
        # Add info text
        info_text = f"{detector.classifier_type.upper()} | Faces: {face_count} | FPS: {detector.fps:.1f}"
        cv2.putText(frame_with_detections, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add feature detection status
        features_text = f"Eyes: {'ON' if detect_eyes else 'OFF'} | Smiles: {'ON' if detect_smiles else 'OFF'}"
        cv2.putText(frame_with_detections, features_text, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Display frame
        cv2.imshow('Face Detection', frame_with_detections)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('h'):
            detector = FaceDetector('haar')
            print("Switched to Haar classifier")
        elif key == ord('l'):
            detector = FaceDetector('lbp')
            print("Switched to LBP classifier")
        elif key == ord('e'):
            detect_eyes = not detect_eyes
            print(f"Eye detection: {'ON' if detect_eyes else 'OFF'}")
        elif key == ord('s'):
            detect_smiles = not detect_smiles
            print(f"Smile detection: {'ON' if detect_smiles else 'OFF'}")
        elif key == ord('c'):
            detector.save_snapshot(frame_with_detections, face_count)
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Application closed")

if __name__ == "__main__":
    main()
