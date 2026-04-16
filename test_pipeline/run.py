import argparse
import os
import sys
import logging

# Ensure current dir is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pipeline

def main():
    parser = argparse.ArgumentParser(description="Professional 3D Reconstruction Pipeline")
    parser.add_argument("-i", "--input", required=True, help="Input directory of image frames")
    parser.add_argument("-o", "--output", required=True, help="Output directory for 3D results")
    parser.add_argument("--mode", default="video", choices=["video", "photo"], help="Reconstruction mode")
    
    args = parser.parse_args()
    
    # Run the pipeline
    success = pipeline.run_pipeline(args.input, args.output)
    
    if success:
        print("\n[✓] Reconstruction Complete!")
    else:
        print("\n[✗] Reconstruction Failed. See logs for details.")
        sys.exit(1)

if __name__ == "__main__":
    main()
