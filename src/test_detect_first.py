import cv2
import numpy as np

def get_initial_bbox(video_path):
    cap = cv2.VideoCapture(video_path)
    fgbg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50, detectShadows=False)
    
    frame_count = 0
    bbox = None
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        fgmask = fgbg.apply(frame)
        if frame_count < 5:  # Skip first few frames to let background model initialize
            frame_count += 1
            continue
            
        # Morphological operations
        kernel = np.ones((5,5), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_contours = [c for c in contours if cv2.contourArea(c) > 100]
        if valid_contours:
            largest = max(valid_contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            bbox = (x, y, w, h)
            break
            
        frame_count += 1
        
    cap.release()
    return bbox, frame_count

print("58_1:", get_initial_bbox('/Volumes/SeagateSSD/New_Analysis/58_1.MP4'))
print("85_1:", get_initial_bbox('/Volumes/SeagateSSD/New_Analysis/85_1.MP4'))
