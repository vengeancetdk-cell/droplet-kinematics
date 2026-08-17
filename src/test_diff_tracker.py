import cv2
import numpy as np
import sys

def test_tracker(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, bg_frame = cap.read()
    if not ret: return
    bg_gray = cv2.cvtColor(bg_frame, cv2.COLOR_BGR2GRAY)
    
    # skip to frame 100
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
    ret, test_frame = cap.read()
    test_gray = cv2.cvtColor(test_frame, cv2.COLOR_BGR2GRAY)
    
    diff = cv2.absdiff(bg_gray, test_gray)
    _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) > 100]
    
    print(f"Found {len(valid_contours)} moving blobs.")

test_tracker("/Volumes/SeagateSSD/New_Analysis/58_1.MP4")
