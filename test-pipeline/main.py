import argparse
import sys
import os

from core.pipeline import DigitalTwinPipeline
from utils.logger import logger

def main():
    parser = argparse.ArgumentParser(description="Depth Anything 3 + COLMAP Scalable Digital Twin Pipeline")
    parser.add_argument("input_dir", type=str, help="Directory containing input images")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        logger.error(f"Input directory does not exist: {args.input_dir}")
        sys.exit(1)
        
    pipeline = DigitalTwinPipeline(args.input_dir)
    pipeline.run()

if __name__ == "__main__":
    main()
