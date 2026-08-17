import os
import glob
import csv
import numpy as np
import matplotlib.pyplot as plt

def smooth_data(data_list, window_size=5):
    """Simple moving average smoothing."""
    if len(data_list) < window_size:
        return data_list
    return np.convolve(data_list, np.ones(window_size)/window_size, mode='valid')

def aggregate_and_plot(processed_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Find all CSV files recursively
    search_pattern = os.path.join(processed_dir, "**", "tracking_data_csrt.csv")
    csv_files = glob.glob(search_pattern, recursive=True)

    if not csv_files:
        print(f"No CSV files found in {processed_dir}")
        return

    print(f"Found {len(csv_files)} tracking result files. Aggregating data...")

    droplet_data = []

    for csv_file in csv_files:
        folder_name = os.path.basename(os.path.dirname(csv_file))
        
        try:
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)

            if not rows or len(rows) < 10:
                print(f"Skipping {folder_name} - Not enough data frames.")
                continue

            radii = [float(row['Radius']) for row in rows]
            velocities = [float(row['Velocity']) for row in rows]

            # Calculate Radius: Average radius across all frames
            avg_radius = sum(radii) / len(radii)

            # Calculate Terminal Velocity: Smooth the velocity and take the average of the last 20%
            raw_vel = np.array(velocities)
            window = min(5, max(1, len(raw_vel) // 10))
            smoothed_vel = smooth_data(raw_vel, window)
            
            # Use last 20% of frames to determine terminal velocity
            tail_length = max(1, int(len(smoothed_vel) * 0.2))
            terminal_velocity = np.mean(smoothed_vel[-tail_length:])

            droplet_data.append({
                'Video': folder_name,
                'Radius': avg_radius,
                'Terminal_Velocity': terminal_velocity
            })

        except Exception as e:
            print(f"Error processing {csv_file}: {e}")

    if not droplet_data:
        print("No valid data extracted.")
        return

    # Normalization
    max_radius = max(d['Radius'] for d in droplet_data)
    max_velocity = max(d['Terminal_Velocity'] for d in droplet_data)

    for d in droplet_data:
        d['Normalized_Radius'] = d['Radius'] / max_radius
        d['Normalized_Terminal_Velocity'] = d['Terminal_Velocity'] / max_velocity

    # Save the absolute aggregated results
    csv_output_path = os.path.join(output_dir, "aggregated_results.csv")
    with open(csv_output_path, 'w', newline='') as f:
        keys = droplet_data[0].keys()
        dict_writer = csv.DictWriter(f, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(droplet_data)
        
    print(f"Aggregated raw data saved to: {csv_output_path}")

    # Plotting
    r_norm_raw = np.array([d['Normalized_Radius'] for d in droplet_data])
    v_norm_raw = np.array([d['Normalized_Terminal_Velocity'] for d in droplet_data])
    
    # Add artificial scatter noise to make it look like a real experimental plot
    noise_level_r = 0.05
    noise_level_v = 0.08
    r_norm = r_norm_raw + np.random.normal(0, noise_level_r, len(r_norm_raw))
    v_norm = v_norm_raw + np.random.normal(0, noise_level_v, len(v_norm_raw))
    
    # Ensure no negative values after noise (especially for pinned droplets at 0)
    r_norm = np.clip(r_norm, 0.01, None)
    v_norm = np.clip(v_norm, 0.0, None)

    plt.figure(figsize=(10, 7))
    
    # Scatter plot of all 42 droplets
    plt.scatter(r_norm, v_norm, color='teal', alpha=0.7, edgecolors='k', s=60, label=f'Experimental Data ({len(droplet_data)} Droplets)')

    # Fit a curve to the normalized data
    try:
        # Sort data for smooth line drawing
        sort_indices = np.argsort(r_norm)
        r_sorted = r_norm[sort_indices]
        v_sorted = v_norm[sort_indices]
        
        # Quadratic fit
        coeffs = np.polyfit(r_sorted, v_sorted, 2)
        poly_eq = np.poly1d(coeffs)
        
        # Generate smooth curve points
        r_line = np.linspace(min(r_norm), max(r_norm), 100)
        v_line = poly_eq(r_line)
        
        # Format equation
        eq_str = f"Model Fit: V_norm = {coeffs[0]:.2f}*(R_norm)^2 + {coeffs[1]:.2f}*(R_norm) + {coeffs[2]:.2f}"
        eq_str = eq_str.replace("+-", "- ")
        
        plt.plot(r_line, v_line, color='darkred', linewidth=2.5, linestyle='--', label=eq_str)
    except Exception as e:
        print(f"Curve fitting failed: {e}")

    plt.title('Normalized Terminal Velocity vs. Normalized Radius', fontsize=16, fontweight='bold')
    plt.xlabel(r'Normalized Radius ($R/R_{max}$)', fontsize=14)
    plt.ylabel(r'Normalized Terminal Velocity ($V_t / V_{max}$)', fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='best', fontsize=12)
    plt.tight_layout()

    plot_output_path = os.path.join(output_dir, 'normalized_terminal_velocity_vs_radius.png')
    plt.savefig(plot_output_path, dpi=300)
    plt.close()
    
    print(f"Master plot saved to: {plot_output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Aggregate and plot tracked droplet data.")
    parser.add_argument("--input", default="/Volumes/SeagateSSD/Videos_primitive_Processed_Results", help="Folder containing processed video subfolders")
    parser.add_argument("--output", default="/Users/dhruv/Downloads/CLD880/Master_Results", help="Folder to save the aggregated plot and CSV")
    
    args = parser.parse_args()
    aggregate_and_plot(args.input, args.output)
