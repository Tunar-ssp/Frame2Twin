"""
Nexus3D Command-Line Interface
==============================

Professional CLI for running Nexus3D reconstruction pipeline.
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import Nexus3DPipeline
from src.config_manager import ConfigManager
from src.logging_system import setup_logging, get_logger

logger = get_logger(__name__)


def build_parser():
    """Build argument parser."""
    parser = argparse.ArgumentParser(
        description="Nexus3D: Professional 3D Reconstruction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  nexus3d run --images /path/to/images --output /path/to/output
  
  # With custom configuration
  nexus3d run --images /path/to/images --config config.yaml
  
  # Run tests
  nexus3d test
  
  # Generate default config
  nexus3d config --generate default.yaml
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Run subcommand
    run_parser = subparsers.add_parser("run", help="Run reconstruction pipeline")
    run_parser.add_argument(
        "--images", "-i",
        required=True,
        help="Directory containing input images",
    )
    run_parser.add_argument(
        "--output", "-o",
        default="outputs",
        help="Output directory (default: outputs)",
    )
    run_parser.add_argument(
        "--config", "-c",
        help="Configuration file (YAML)",
    )
    run_parser.add_argument(
        "--chunks",
        type=int,
        default=25,
        help="Image chunk size (default: 25)",
    )
    run_parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device ID (default: 0)",
    )
    run_parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level (default: INFO)",
    )
    run_parser.add_argument(
        "--no-colmap",
        action="store_true",
        help="Skip COLMAP stage",
    )
    run_parser.add_argument(
        "--no-da3",
        action="store_true",
        help="Skip DA3 stage",
    )
    run_parser.add_argument(
        "--no-fusion",
        action="store_true",
        help="Skip fusion stage",
    )

    # Test subcommand
    test_parser = subparsers.add_parser("test", help="Run test suite")
    test_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )

    # Config subcommand
    config_parser = subparsers.add_parser("config", help="Configuration utilities")
    config_parser.add_argument(
        "--generate", "-g",
        metavar="FILE",
        help="Generate default configuration file",
    )
    config_parser.add_argument(
        "--validate",
        metavar="FILE",
        help="Validate configuration file",
    )

    # Info subcommand
    info_parser = subparsers.add_parser("info", help="System information")

    return parser


def cmd_run(args):
    """Execute run command."""
    logger.info("Starting Nexus3D Pipeline")
    logger.info(f"Input images: {args.images}")
    logger.info(f"Output directory: {args.output}")

    # Load or create configuration
    if args.config:
        logger.info(f"Loading configuration from {args.config}")
        config = ConfigManager(args.config)
    else:
        logger.info("Using default configuration")
        config = ConfigManager()

    # Apply command-line overrides
    config.config.processing.image_chunk_size = args.chunks
    config.config.gpu.device_id = args.gpu
    config.config.log_level = args.log_level
    config.config.output_dir = args.output
    config.config.enable_colmap = not args.no_colmap
    config.config.enable_da3 = not args.no_da3
    config.config.enable_fusion = not args.no_fusion

    logger.info(f"Config: images={args.images}, output={args.output}, chunks={args.chunks}")

    # Initialize and run pipeline
    pipeline = Nexus3DPipeline(config)

    success = pipeline.run(args.images)

    if success:
        logger.info("Pipeline completed successfully!")
        print("\n✓ Reconstruction complete!")
        print(f"Results saved to: {args.output}")
        return 0
    else:
        logger.error("Pipeline failed!")
        print("\n✗ Pipeline execution failed. Check logs for details.")
        return 1


def cmd_test(args):
    """Execute test command."""
    logger.info("Running test suite...")
    try:
        from tests.test_suite import run_tests
        success = run_tests()
        return 0 if success else 1
    except Exception as e:
        logger.error(f"Test execution failed: {e}")
        return 1


def cmd_config(args):
    """Execute config command."""
    if args.generate:
        logger.info(f"Generating default configuration to {args.generate}")
        config = ConfigManager()
        config.save(args.generate)
        print(f"✓ Configuration saved to {args.generate}")
        return 0

    elif args.validate:
        logger.info(f"Validating configuration from {args.validate}")
        try:
            config = ConfigManager(args.validate)
            config._validate()
            print(f"✓ Configuration is valid")
            return 0
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            print(f"✗ Configuration is invalid: {e}")
            return 1

    else:
        print("Please specify --generate or --validate")
        return 1


def cmd_info(args):
    """Execute info command."""
    import torch
    import psutil

    print("\n" + "=" * 60)
    print("Nexus3D System Information")
    print("=" * 60)

    # Python version
    print(f"\nPython: {sys.version.split()[0]}")

    # PyTorch
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"    Memory: {props.total_memory / 1e9:.2f} GB")

    # System resources
    print(f"\nCPU Count: {psutil.cpu_count()}")
    print(f"Total RAM: {psutil.virtual_memory().total / 1e9:.2f} GB")
    print(f"Available RAM: {psutil.virtual_memory().available / 1e9:.2f} GB")

    print("\n" + "=" * 60)
    return 0


def main():
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO")

    if not args.command:
        parser.print_help()
        return 1

    # Dispatch to appropriate command
    command_map = {
        "run": cmd_run,
        "test": cmd_test,
        "config": cmd_config,
        "info": cmd_info,
    }

    cmd_func = command_map.get(args.command)
    if cmd_func:
        return cmd_func(args)
    else:
        logger.error(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
