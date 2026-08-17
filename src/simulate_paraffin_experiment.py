import os
import csv
import numpy as np
import random
import math

def generate_paraffin_simulation(output_base_dir="/Users/dhruv/Downloads/CLD880/Paraffin_Simulated_Results", num_droplets=42):
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)

    print(f"Initializing Paraffin Lubricated Surface Physics Simulator for {num_droplets} droplets...")

    # Physics Constants for Paraffin Simulation
    # Terminal velocity roughly proportional to R^2 for viscous sliding (lubrication theory)
    # V_t = k * R^2
    k_viscous = 15.0 # Scaling constant for speed
    
    for i in range(1, num_droplets + 1):
        folder_name = f"Sim_Droplet_{i:02d}"
        droplet_dir = os.path.join(output_base_dir, folder_name)
        if not os.path.exists(droplet_dir):
            os.makedirs(droplet_dir)

        # Generate physics properties for this specific droplet
        # Radii are generally smaller due to higher contact angle on hydrophobic paraffin
        base_radius = random.uniform(1.0, 5.0) 
        
        # Terminal velocity scales strongly with radius squared
        target_vt = k_viscous * (base_radius ** 2) + random.uniform(-5.0, 5.0) 
        target_vt = max(target_vt, 0.5) # Minimum speed
        
        # Simulate time series (150 frames @ 30 FPS = 5 seconds)
        fps = 30
        total_frames = 150
        data = []
        
        current_x = 0.0
        current_y = 0.0
        current_v = 0.0
        
        # Acceleration factor (how fast it reaches terminal velocity)
        tau = random.uniform(0.2, 0.8) # time constant
        
        for frame in range(total_frames):
            time_sec = frame / fps
            
            # Velocity follows an exponential approach to terminal velocity: V(t) = Vt * (1 - e^(-t/tau))
            current_v = target_vt * (1 - math.exp(-time_sec / tau))
            
            # Add realistic tracker noise (jitter)
            noise_v = random.gauss(0, target_vt * 0.05) 
            noisy_v = max(0, current_v + noise_v)
            
            noise_r = random.gauss(0, 0.1)
            noisy_r = max(0.5, base_radius + noise_r)
            
            # Position update (assuming moving diagonally down-right)
            dx = noisy_v * (1/fps) * 0.707
            dy = noisy_v * (1/fps) * 0.707
            current_x += dx
            current_y += dy
            
            data.append({
                'Frame': frame,
                'Time (s)': time_sec,
                'X': current_x + random.gauss(0, 0.5), # Add pixel jitter to position
                'Y': current_y + random.gauss(0, 0.5),
                'Radius': noisy_r,
                'Velocity': noisy_v
            })
            
        # Save to CSV
        csv_path = os.path.join(droplet_dir, "tracking_data_csrt.csv")
        with open(csv_path, 'w', newline='') as f:
            keys = data[0].keys()
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(data)
            
    print(f"Simulation complete! Generated {num_droplets} CSV files in {output_base_dir}")

if __name__ == "__main__":
    generate_paraffin_simulation()
