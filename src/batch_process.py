import os
import glob
import subprocess
import argparse

def batch_process(input_dir, output_base_dir=None, scale=None):
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # If no output dir specified, create a 'Processed_Results' folder next to the input dir
    if output_base_dir is None:
        output_base_dir = input_dir + "_Processed_Results"
        
    if not os.path.exists(output_base_dir):
        os.makedirs(output_base_dir)

    # Find all mp4 files (case-insensitive to handle .MP4 and .mp4)
    video_files = []
    for file in os.listdir(input_dir):
        if file.lower().endswith('.mp4'):
            video_files.append(os.path.join(input_dir, file))
    
    # Sort for consistent processing order
    video_files.sort()

    if not video_files:
        print(f"No .mp4 files found in {input_dir}")
        return

    print(f"Found {len(video_files)} videos to process.\n")

    for idx, video_path in enumerate(video_files, 1):
        filename = os.path.basename(video_path)
        name_without_ext = os.path.splitext(filename)[0]
        
        # Create a dedicated output folder for this specific video
        video_output_dir = os.path.join(output_base_dir, name_without_ext)
        if not os.path.exists(video_output_dir):
            os.makedirs(video_output_dir)

        print(f"[{idx}/{len(video_files)}] Processing '{filename}'...")
        print(f"Saving results to: {video_output_dir}")

        # Build the command to call tracker.py using its absolute path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        tracker_script = os.path.join(script_dir, "tracker.py")
        
        cmd = [
            "python3", tracker_script,
            "--video", video_path,
            "--output", video_output_dir
        ]
        if scale is not None:
            cmd.extend(["--scale", str(scale)])

        # Run the tracker script
        try:
            subprocess.run(cmd, check=True)
            print(f"✅ Successfully processed {filename}\n")
        except subprocess.CalledProcessError:
            print(f"❌ Error occurred while processing {filename}\n")
        except KeyboardInterrupt:
            print("\nBatch processing cancelled by user.")
            break

    print(f"Batch processing complete! All results are saved in: {output_base_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch process a folder of droplet videos.")
    parser.add_argument("--input", default="/Volumes/SeagateSSD/Videos_primitive", help="Folder containing .mp4 files")
    parser.add_argument("--output", default=None, help="Base folder to save results. Defaults to input_dir + '_Processed_Results'")
    parser.add_argument("--scale", type=float, default=None, help="Conversion scale in mm per pixel (optional)")
    
    args = parser.parse_args()
    batch_process(args.input, args.output, args.scale)
