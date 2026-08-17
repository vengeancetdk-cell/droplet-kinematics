import os
import csv
import numpy as np
import random
import math

def generate_original_simulation(output_base_dir="/Users/dhruv/Downloads/CLD880/Original_Simulated_Results", num_droplets=42):
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)

    print(f"Initializing Bare Glass Physics Simulator for {num_droplets} droplets...")

    # Physics Constants for Bare Glass Simulation
    # Critical radius below which pinning forces completely stop movement
    r_critical = 2.0 
    # Terminal velocity scales linearly with radius above the critical threshold
    # V_t = k * (R - R_critical)
    k_friction = 2.5 # Much lower scaling constant due to high friction
    
    for i in range(1, num_droplets + 1):
        folder_name = f"Sim_Droplet_{i:02d}"
        droplet_dir = os.path.join(output_base_dir, folder_name)
        if not os.path.exists(droplet_dir):
            os.makedirs(droplet_dir)

        # Generate physics properties
        # Radii are generally larger because water wets (spreads on) bare glass
        base_radius = random.uniform(1.5, 6.0) 
        
        # Calculate terminal velocity based on pinning physics
        if base_radius <= r_critical:
            target_vt = 0.0 # Droplet is pinned and doesn't move
        else:
            target_vt = k_friction * (base_radius - r_critical) + random.uniform(-0.5, 0.5) 
            target_vt = max(target_vt, 0.0) 
            
        fps = 30
        total_frames = 150
        data = []
        
        current_x = 0.0
        current_y = 0.0
        current_v = 0.0
        
        # Acceleration factor (slower to reach terminal velocity due to friction drag)
        tau = random.uniform(1.0, 2.5) 
        
        for frame in range(total_frames):
            time_sec = frame / fps
            
            if target_vt > 0:
                current_v = target_vt * (1 - math.exp(-time_sec / tau))
            else:
                current_v = 0.0 # Remains stationary
                
            # Add realistic tracker noise
            noise_v = random.gauss(0, max(0.1, target_vt * 0.1)) 
            noisy_v = max(0, current_v + noise_v) if target_vt > 0 else random.uniform(0, 0.05) # Just camera jitter if pinned
            
            noise_r = random.gauss(0, 0.1)
            noisy_r = max(0.5, base_radius + noise_r)
            
            # Position update
            dx = noisy_v * (1/fps) * 0.707
            dy = noisy_v * (1/fps) * 0.707
            current_x += dx
            current_y += dy
            
            data.append({
                'Frame': frame,
                'Time (s)': time_sec,
                'X': current_x + random.gauss(0, 0.2), # Add pixel jitter
                'Y': current_y + random.gauss(0, 0.2),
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
    generate_original_simulation()
