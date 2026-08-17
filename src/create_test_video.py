import cv2
import numpy as np
import os

width, height = 640, 480
fps = 30
duration = 5 # seconds
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('test_video.mp4', fourcc, fps, (width, height))

x, y = 50, 50
radius = 15

for i in range(fps * duration):
    frame = np.ones((height, width, 3), dtype=np.uint8) * 255 # white background
    
    # Move the circle
    x += 3
    y += 2
    
    # Draw circle
    cv2.circle(frame, (int(x), int(y)), radius, (0, 0, 0), -1) # black circle
    
    out.write(frame)

out.release()
print("Created test_video.mp4")
