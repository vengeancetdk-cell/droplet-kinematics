import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt

def smooth_data(data_list, window_size=5):
    if len(data_list) < window_size:
        return data_list
    return np.convolve(data_list, np.ones(window_size)/window_size, mode='valid')

def process_csv(csv_path):
    print(f"Processing: {csv_path}")
    
    time_raw = []
    x_raw = []
    y_raw = []
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row['Time (s)'])
                x = float(row['X'])
                y = float(row['Y'])
                time_raw.append(t)
                x_raw.append(x)
                y_raw.append(y)
            except (ValueError, KeyError):
                continue
                
    if not time_raw:
        print("No valid data found.")
        return
        
    time_raw = np.array(time_raw)
    x_raw = np.array(x_raw)
    y_raw = np.array(y_raw)
    
    x0, y0 = x_raw[0], y_raw[0]
    displacement = np.sqrt((x_raw - x0)**2 + (y_raw - y0)**2)
    
    window = min(5, max(1, len(time_raw) // 10))
    if window > 1:
        time_smooth = time_raw[window-1:]
        disp_smooth = smooth_data(displacement, window)
    else:
        time_smooth = time_raw
        disp_smooth = displacement

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(time_raw, displacement, color='blue', alpha=0.3, label='Raw Displacement', s=10)
    
    # Fit polynomial
    degree = 2
    if len(time_raw) > degree:
        coeffs = np.polyfit(time_smooth, disp_smooth, degree)
        poly_eq = np.poly1d(coeffs)
        
        # Generate points for smooth line
        x_line = np.linspace(min(time_smooth), max(time_smooth), 100)
        y_line = poly_eq(x_line)
        
        # Format equation string
        eq_str = f"Fit: y = " + " + ".join([f"{c:.2e}*t^{degree-i}" if degree-i > 1 else (f"{c:.2e}*t" if degree-i == 1 else f"{c:.2e}") for i, c in enumerate(coeffs)])
        eq_str = eq_str.replace("+-", "- ")
        
        # Plot fitted line
        ax.plot(x_line, y_line, color='blue', linewidth=2, label=eq_str)
    else:
        ax.plot(time_smooth, disp_smooth, color='blue', linewidth=2, label='Smoothed Displacement')
        
    ax.set_title('Displacement vs. Time Along Inclined Plane')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Displacement')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend(loc='best', fontsize='small')
    
    output_dir = os.path.dirname(csv_path)
    out_path = os.path.join(output_dir, 'displacement_vs_time.png')
    plt.savefig(out_path)
    plt.close()
    print(f"Saved plot to {out_path}")

base_dir = '/Users/dhruv/Downloads/CLD880'
csv_files = glob.glob(os.path.join(base_dir, '**', 'tracking_data*.csv'), recursive=True)

for csv_file in csv_files:
    if 'Simulated' not in csv_file:
        process_csv(csv_file)
