import cv2
import os

def extract(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(output_path, frame)
    cap.release()

extract('/Volumes/SeagateSSD/New_Analysis/Calibration.MP4', '/Users/dhruv/Downloads/CLD880/calibration_frame.jpg')
extract('/Volumes/SeagateSSD/New_Analysis/58_1.MP4', '/Users/dhruv/Downloads/CLD880/droplet_58_1_frame.jpg')
print("Frames extracted.")
