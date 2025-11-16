import cv2
import os

class VisionAI:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    def detect_objects(self, image_path):
        base_path = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_path, image_path)
        img = cv2.imread(full_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        detected = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        print("Faces detectadas:", len(detected))
        for (x, y, w, h) in detected:
            cv2.rectangle(img, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.imshow('Detections', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
