import cv2
import numpy as np

def test_bg_sub(video_path):
    cap = cv2.VideoCapture(video_path)
    fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
    
    frame_count = 0
    detected_centroids = []
    
    while cap.isOpened() and frame_count < 100:
        ret, frame = cap.read()
        if not ret:
            break
            
        fgmask = fgbg.apply(frame)
        
        # Morphological operations to clean up
        kernel = np.ones((5,5), np.uint8)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 50:
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    detected_centroids.append((cx, cy))
                    
        frame_count += 1
        
    cap.release()
    print(f"Processed 100 frames. Detected centroids: {len(detected_centroids)}")
    if len(detected_centroids) > 0:
        print(f"First 5: {detected_centroids[:5]}")
        
test_bg_sub('/Volumes/SeagateSSD/New_Analysis/58_1.MP4')
