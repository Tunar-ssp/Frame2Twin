"""
Nexus3D Test Runner
===================

Unified test runner with multiple execution modes:
- Quick: Fast unit tests only
- Full: All tests including slow ones  
- GPU: GPU-dependent tests
- CI: Continuous integration mode
"""

import sys
import os
import argparse
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

# Add project to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestRunner:
    """Professional test runner with reporting."""
    
    def __init__(self, verbose: bool = True, color: bool = True):
        self.verbose = verbose
        self.color = color
        self.results = {}
        
    def _color(self, text: str, color: str) -> str:
        """Add ANSI color codes if enabled."""
        if not self.color:
            return text
        
        colors = {
            'green': '\033[92m',
            'red': '\033[91m',
            'yellow': '\033[93m',
            'blue': '\033[94m',
            'reset': '\033[0m',
        }
        return f"{colors.get(color, '')}{text}{colors['reset']}"
    
    def _print_header(self, title: str):
        """Print section header."""
        width = 70
        print("\n" + "=" * width)
        print(title.center(width))
        print("=" * width)
    
    def _print_result(self, name: str, passed: bool, duration: float):
        """Print test result line."""
        status = "✓ PASS" if passed else "✗ FAIL"
        color = "green" if passed else "red"
        print(f"  {self._color(status, color)} | {name:<40} | {duration:.2f}s")
    
    def run_quick(self) -> bool:
        """Run quick unit tests only."""
        self._print_header("QUICK TEST SUITE (Unit Tests Only)")
        
        start = time.time()
        
        # Run with pytest markers
        cmd = [
            sys.executable, "-m", "pytest",
            str(PROJECT_ROOT / "tests"),
            "-v",
            "-m", "not slow and not gpu",
            "--tb=short",
            "-x"  # Stop on first failure
        ]
        
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        
        elapsed = time.time() - start
        print(f"\nQuick tests completed in {elapsed:.1f}s")
        
        return result.returncode == 0
    
    def run_full(self) -> bool:
        """Run full test suite including slow tests."""
        self._print_header("FULL TEST SUITE (All Tests)")
        
        start = time.time()
        
        cmd = [
            sys.executable, "-m", "pytest",
            str(PROJECT_ROOT / "tests"),
            "-v",
            "--tb=short",
        ]
        
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        
        elapsed = time.time() - start
        print(f"\nFull tests completed in {elapsed:.1f}s")
        
        return result.returncode == 0
    
    def run_gpu(self) -> bool:
        """Run GPU-dependent tests."""
        self._print_header("GPU TEST SUITE (CUDA Required)")
        
        # Check CUDA available
        try:
            import torch
            if not torch.cuda.is_available():
                print(self._color("\n✗ CUDA not available!", "red"))
                return False
            print(f"\nFound GPU: {torch.cuda.get_device_name(0)}")
        except ImportError:
            print(self._color("\n✗ PyTorch not installed!", "red"))
            return False
        
        start = time.time()
        
        cmd = [
            sys.executable, "-m", "pytest",
            str(PROJECT_ROOT / "tests"),
            "-v",
            "-m", "gpu",
            "--tb=short",
        ]
        
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        
        elapsed = time.time() - start
        print(f"\nGPU tests completed in {elapsed:.1f}s")
        
        return result.returncode == 0
    
    def run_ci(self) -> bool:
        """Run CI-friendly tests (no GPU, generate reports)."""
        self._print_header("CI TEST SUITE (No GPU)")
        
        start = time.time()
        
        cmd = [
            sys.executable, "-m", "pytest",
            str(PROJECT_ROOT / "tests"),
            "-v",
            "-m", "not gpu",
            "--tb=line",
            "--junitxml=test-results.xml",
            "--cov=src",
            "--cov-report=xml",
            "--cov-report=term",
        ]
        
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        
        elapsed = time.time() - start
        print(f"\nCI tests completed in {elapsed:.1f}s")
        print("Reports generated: test-results.xml, coverage.xml")
        
        return result.returncode == 0
    
    def run_specific(self, test_path: str) -> bool:
        """Run specific test file."""
        self._print_header(f"RUNNING: {test_path}")
        
        cmd = [
            sys.executable, "-m", "pytest",
            test_path,
            "-v",
            "--tb=short",
        ]
        
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        
        return result.returncode == 0


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Nexus3D Test Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tests/test_runner.py quick      # Fast unit tests
  python tests/test_runner.py full       # All tests (slow)
  python tests/test_runner.py gpu        # GPU tests only
  python tests/test_runner.py ci          # CI mode with reports
  python tests/test_runner.py specific tests/test_checkpoint.py
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["quick", "full", "gpu", "ci", "specific"],
        help="Test execution mode"
    )
    
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable colored output"
    )
    
    parser.add_argument(
        "test_path",
        nargs="?",
        help="Specific test file to run (for 'specific' mode)"
    )
    
    args = parser.parse_args()
    
    runner = TestRunner(color=not args.no_color)
    
    success = False
    
    if args.mode == "quick":
        success = runner.run_quick()
    elif args.mode == "full":
        success = runner.run_full()
    elif args.mode == "gpu":
        success = runner.run_gpu()
    elif args.mode == "ci":
        success = runner.run_ci()
    elif args.mode == "specific":
        if not args.test_path:
            print("Error: test_path required for 'specific' mode")
            sys.exit(1)
        success = runner.run_specific(args.test_path)
    
    if success:
        print("\n" + runner._color("✓ All tests passed!", "green"))
        sys.exit(0)
    else:
        print("\n" + runner._color("✗ Some tests failed!", "red"))
        sys.exit(1)


if __name__ == "__main__":
    main()
