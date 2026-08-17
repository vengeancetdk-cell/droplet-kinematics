import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
import argparse
import os

def track_droplet(video_path, output_dir, scale_mm_per_pixel=None, show_video=False):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video stream or file: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video FPS: {fps}, Total Frames: {total_frames}, Resolution: {width}x{height}")

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video_path = os.path.join(output_dir, "tracked_output_csrt.mp4")
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    # Read first frame to initialize ROI
    ret, frame = cap.read()
    if not ret:
        print("Cannot read the first frame.")
        return

    print("\n--- ACTION REQUIRED ---")
    print("A window will open displaying the first frame.")
    print("1. Use your mouse to draw a box around the droplet.")
    print("2. Press SPACE or ENTER to confirm the selection.")
    print("3. Press 'c' to cancel and try drawing again.")
    print("-----------------------\n")
    
    # Let user select ROI
    bbox = cv2.selectROI("Select Droplet (Press ENTER to confirm)", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select Droplet (Press ENTER to confirm)")
    
    # Check if user cancelled selection
    if bbox[2] == 0 or bbox[3] == 0:
        print("ROI selection cancelled. Exiting.")
        return

    # Initialize Tracker
    tracker = cv2.TrackerMIL_create()
    tracker.init(frame, bbox)
    print("Tracker initialized successfully! Processing video...")

    data = []
    prev_centroid = None
    prev_time = 0

    # Process first frame data manually since we already read it
    time_sec = 0
    x, y, w, h = bbox
    cx = x + w / 2
    cy = y + h / 2
    radius = (w + h) / 4
    
    # Store frame 0 data
    data.append({
        'Frame': 0,
        'Time (s)': time_sec,
        'X': cx * scale_mm_per_pixel if scale_mm_per_pixel else cx,
        'Y': cy * scale_mm_per_pixel if scale_mm_per_pixel else cy,
        'Radius': radius * scale_mm_per_pixel if scale_mm_per_pixel else radius,
        'Velocity': 0
    })
    prev_centroid = (cx, cy)
    prev_time = time_sec
    
    # Draw tracking for first frame
    cv2.rectangle(frame, (int(x), int(y)), (int(x + w), int(y + h)), (255, 0, 0), 2)
    cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
    out.write(frame)

    frame_num = 1
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        time_sec = frame_num / fps

        # Update tracker
        success, bbox = tracker.update(frame)

        if success:
            x, y, w, h = [int(v) for v in bbox]
            
            # Calculate coordinates and radius
            cx = x + w / 2
            cy = y + h / 2
            radius = (w + h) / 4
            
            # Calculate velocity
            velocity = 0
            if prev_centroid is not None:
                dt = time_sec - prev_time
                if dt > 0:
                    dx = cx - prev_centroid[0]
                    dy = cy - prev_centroid[1]
                    dist = np.sqrt(dx**2 + dy**2)
                    velocity = dist / dt
                    
            # Apply scale if provided
            actual_cx = cx * scale_mm_per_pixel if scale_mm_per_pixel else cx
            actual_cy = cy * scale_mm_per_pixel if scale_mm_per_pixel else cy
            actual_radius = radius * scale_mm_per_pixel if scale_mm_per_pixel else radius
            actual_velocity = velocity * scale_mm_per_pixel if scale_mm_per_pixel else velocity
            
            # Store data
            data.append({
                'Frame': frame_num,
                'Time (s)': time_sec,
                'X': actual_cx,
                'Y': actual_cy,
                'Radius': actual_radius,
                'Velocity': actual_velocity
            })
            
            prev_centroid = (cx, cy)
            prev_time = time_sec
            
            # Draw tracking
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"Droplet Vel: {actual_velocity:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Tracking Failure", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        out.write(frame)
        if show_video:
            cv2.imshow('Frame', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        frame_num += 1
        
        # Update progress bar
        progress = frame_num / total_frames if total_frames > 0 else 0
        bar_length = 40
        filled_length = int(bar_length * progress)
        bar = '=' * filled_length + '-' * (bar_length - filled_length)
        print(f'\rProcessing frames: [{bar}] {progress:.1%} ({frame_num}/{total_frames})', end='', flush=True)

    print() # Add a newline after the progress bar finishes
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("Tracking complete. Generating plots...")
    generate_plots(data, output_dir, scale_mm_per_pixel)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "tracking_data_csrt.csv")
    if data:
        keys = data[0].keys()
        with open(csv_path, 'w', newline='') as output_file:
            dict_writer = csv.DictWriter(output_file, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(data)
        print(f"Data saved to {csv_path}")

def smooth_data(data_list, window_size=5):
    """Simple moving average smoothing."""
    if len(data_list) < window_size:
        return data_list
    return np.convolve(data_list, np.ones(window_size)/window_size, mode='valid')

def generate_plots(data, output_dir, scale_mm_per_pixel=None):
    if not data:
        print("No tracking data available to plot.")
        return

    # Extract raw data
    x_raw = np.array([d['X'] for d in data])
    y_raw = np.array([d['Y'] for d in data])
    time_raw = np.array([d['Time (s)'] for d in data])
    radius_raw = np.array([d['Radius'] for d in data])
    velocity_raw = np.array([d['Velocity'] for d in data])

    # Apply moving average smoothing (except for time)
    window = min(5, max(1, len(data) // 10)) # dynamic window size
    time_smooth = time_raw[window-1:] # align time with valid convolve mode
    
    x_smooth = smooth_data(x_raw, window)
    y_smooth = smooth_data(y_raw, window)
    radius_smooth = smooth_data(radius_raw, window)
    velocity_smooth = smooth_data(velocity_raw, window)

    units = "(mm)" if scale_mm_per_pixel else "(pixels)"
    vel_units = "(mm/s)" if scale_mm_per_pixel else "(pixels/s)"

    # Helper function for polynomial fitting
    def fit_and_plot(ax, x_data, y_data, xlabel, ylabel, title, color, degree=2):
        # Scatter raw smoothed data lightly
        ax.scatter(x_data, y_data, color=color, alpha=0.3, label='Smoothed Data', s=10)
        
        # Fit polynomial
        if len(x_data) > degree:
            coeffs = np.polyfit(x_data, y_data, degree)
            poly_eq = np.poly1d(coeffs)
            
            # Generate points for smooth line
            x_line = np.linspace(min(x_data), max(x_data), 100)
            y_line = poly_eq(x_line)
            
            # Format equation string
            eq_str = f"Fit: y = " + " + ".join([f"{c:.2e}*x^{degree-i}" if degree-i > 1 else (f"{c:.2e}*x" if degree-i == 1 else f"{c:.2e}") for i, c in enumerate(coeffs)])
            eq_str = eq_str.replace("+-", "- ")
            
            # Plot fitted line
            ax.plot(x_line, y_line, color=color, linewidth=2, label=eq_str)
        
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(loc='best', fontsize='small')

    # 1. Trajectory Plot (Linear fit usually better here unless it's a parabola)
    plt.figure(figsize=(8, 6))
    plt.scatter(x_raw, y_raw, color='gray', alpha=0.2, label='Raw Trajectory', s=5)
    plt.plot(x_smooth, y_smooth, color='blue', linewidth=1.5, label='Smoothed Path')
    plt.title('Droplet Trajectory')
    plt.xlabel(f'X Position {units}')
    plt.ylabel(f'Y Position {units}')
    plt.gca().invert_yaxis()
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'trajectory.png'))
    plt.close()

    # 2. Velocity vs Time Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    fit_and_plot(ax, time_smooth, velocity_smooth, 'Time (s)', f'Velocity {vel_units}', 'Velocity vs. Time Model', 'red')
    plt.savefig(os.path.join(output_dir, 'velocity_vs_time.png'))
    plt.close()

    # 3. Radius vs Time Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    fit_and_plot(ax, time_smooth, radius_smooth, 'Time (s)', f'Radius {units}', 'Radius vs. Time Model', 'orange', degree=1) # Radius often changes linearly or remains constant
    plt.savefig(os.path.join(output_dir, 'radius_vs_time.png'))
    plt.close()

    # 4. Velocity vs Radius Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    fit_and_plot(ax, radius_smooth, velocity_smooth, f'Radius {units}', f'Velocity {vel_units}', 'Velocity vs. Radius Model', 'purple')
    plt.savefig(os.path.join(output_dir, 'velocity_vs_radius.png'))
    plt.close()
    
    print("Plots saved successfully with mathematical models.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track a moving droplet using an interactive CSRT tracker.")
    parser.add_argument("--video", required=True, help="Path to the input video file (e.g., .mp4)")
    parser.add_argument("--output", default="output", help="Directory to save the outputs")
    parser.add_argument("--scale", type=float, default=None, help="Conversion scale in mm per pixel (optional)")
    parser.add_argument("--show", action="store_true", help="Display the video while processing")
    
    args = parser.parse_args()
    
    track_droplet(args.video, args.output, args.scale, args.show)
