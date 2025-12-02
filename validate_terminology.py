#!/usr/bin/env python3
"""
Terminology Validation Script
==============================

Validates HegriVRU terminology system:
1. Verifies code cross-references (file:line locations exist)
2. Detects bare "forward" usage in code (should use prefixed terms)
3. Checks terminology consistency in documentation

Usage:
    python validate_terminology.py
    python validate_terminology.py --check-code  # Check code files only
    python validate_terminology.py --check-docs  # Check docs only
"""

import os
import re
import sys
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict


class TerminologyValidator:
    """Validates terminology system consistency."""
    
    def __init__(self, root_dir: str = "."):
        self.root = Path(root_dir)
        self.errors = []
        self.warnings = []
        
        # Code cross-references to validate (from CODE_CROSS_REFERENCE.md)
        self.cross_refs = [
            ("src/manifold_engine/distillery/neural_hologram.py", [20, 165, 438, 500]),
            ("src/physics/wave_optics.py", [54]),
            ("src/physics/wigner.py", [110]),
            ("greens_demo.py", [45]),
            ("src/primitives/csg.py", [20]),
            ("src/primitives/retinal_sensor.py", [50, 100]),
            ("src/discovery/manifold_3d.py", [50]),
            ("train_hologram_v2.py", [30, 50, 100, 150]),
        ]
        
        # Prefixed terms that should be used instead of bare "forward"
        self.valid_prefixes = [
            "field_forward",
            "causal_forward",
            "causal_backward",
            "nn_forward",
            "nn_backward",
            "siren_forward",
            "siren_backward",
        ]
        
    def validate_cross_references(self) -> bool:
        """Verify all file:line cross-references exist."""
        print("\n" + "="*60)
        print("VALIDATING CODE CROSS-REFERENCES")
        print("="*60)
        
        all_valid = True
        
        for filepath, lines in self.cross_refs:
            full_path = self.root / filepath
            
            if not full_path.exists():
                self.errors.append(f"❌ Missing file: {filepath}")
                all_valid = False
                continue
            
            # Check if referenced lines are within file bounds
            try:
                with open(full_path, 'r', encoding='utf-8') as f:
                    file_lines = f.readlines()
                    total_lines = len(file_lines)
                    
                for line_num in lines:
                    if line_num > total_lines:
                        self.warnings.append(
                            f"⚠️  {filepath}:{line_num} exceeds file length ({total_lines} lines)"
                        )
                    else:
                        print(f"✅ {filepath}:{line_num} - OK")
                        
            except Exception as e:
                self.errors.append(f"❌ Error reading {filepath}: {str(e)}")
                all_valid = False
        
        return all_valid
    
    def check_bare_forward_usage(self) -> Dict[str, List[Tuple[int, str]]]:
        """Detect bare 'forward' usage in code files."""
        print("\n" + "="*60)
        print("CHECKING FOR BARE 'FORWARD' USAGE")
        print("="*60)
        
        # Patterns to check
        bare_forward_patterns = [
            re.compile(r'\bforward\s*\('),  # forward(...)
            re.compile(r'\bdef\s+forward\s*\('),  # def forward(...)
            re.compile(r'_forward\s*\('),  # *_forward(...)
            re.compile(r'forward_\w+\s*\('),  # forward_*(...) without prefix
        ]
        
        # Exceptions (these are OK)
        exceptions = [
            re.compile(r'(field|causal|nn|siren)_(forward|backward)'),  # Prefixed terms
            re.compile(r'\.forward\('),  # PyTorch model.forward() - standard convention
            re.compile(r'#.*forward'),  # Comments
            re.compile(r'""".*forward.*"""', re.DOTALL),  # Docstrings
        ]
        
        violations = defaultdict(list)
        
        # Check Python files
        python_files = list(self.root.rglob("*.py"))
        excluded_patterns = ["__pycache__", ".venv", "venv", "build", "dist", ".git"]
        
        for filepath in python_files:
            # Skip excluded directories
            if any(pattern in str(filepath) for pattern in excluded_patterns):
                continue
            
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        # Check if line contains bare "forward"
                        for pattern in bare_forward_patterns:
                            if pattern.search(line):
                                # Check if it's an exception
                                is_exception = any(exc.search(line) for exc in exceptions)
                                
                                if not is_exception:
                                    violations[str(filepath.relative_to(self.root))].append(
                                        (line_num, line.strip())
                                    )
                                    
            except Exception as e:
                self.warnings.append(f"⚠️  Could not read {filepath}: {str(e)}")
        
        # Report violations
        if violations:
            print(f"\n⚠️  Found {sum(len(v) for v in violations.values())} bare 'forward' usages:")
            for filepath, lines in violations.items():
                print(f"\n  {filepath}:")
                for line_num, line in lines[:5]:  # Show first 5 per file
                    print(f"    Line {line_num}: {line[:80]}...")
                if len(lines) > 5:
                    print(f"    ... and {len(lines) - 5} more")
        else:
            print("✅ No bare 'forward' usage detected!")
        
        return violations
    
    def check_terminology_files(self) -> bool:
        """Verify terminology directory structure."""
        print("\n" + "="*60)
        print("VALIDATING TERMINOLOGY DIRECTORY")
        print("="*60)
        
        required_files = [
            "terminology/README.md",
            "terminology/CAUSALITY_DISAMBIGUATION.md",
            "terminology/ABSTRACTION_LEVELS.md",
            "terminology/FIELD_THEORY.md",
            "terminology/NEURAL_UNCERTAINTY.md",
            "terminology/MATHEMATICAL_FOUNDATIONS.md",
            "terminology/CODE_CROSS_REFERENCE.md",
        ]
        
        all_exist = True
        for filepath in required_files:
            full_path = self.root / filepath
            if full_path.exists():
                size_kb = full_path.stat().st_size / 1024
                print(f"✅ {filepath} ({size_kb:.1f} KB)")
            else:
                print(f"❌ {filepath} - MISSING")
                self.errors.append(f"Missing required file: {filepath}")
                all_exist = False
        
        return all_exist
    
    def generate_report(self):
        """Generate validation report."""
        print("\n" + "="*60)
        print("VALIDATION REPORT")
        print("="*60)
        
        if self.errors:
            print(f"\n❌ ERRORS ({len(self.errors)}):")
            for error in self.errors:
                print(f"  {error}")
        
        if self.warnings:
            print(f"\n⚠️  WARNINGS ({len(self.warnings)}):")
            for warning in self.warnings:
                print(f"  {warning}")
        
        if not self.errors and not self.warnings:
            print("\n✅ All validation checks passed!")
            return 0
        elif not self.errors:
            print("\n✅ No critical errors (warnings only)")
            return 0
        else:
            print(f"\n❌ Validation failed with {len(self.errors)} error(s)")
            return 1
    
    def run_all_checks(self) -> int:
        """Run all validation checks."""
        print("\n" + "="*60)
        print("HEGRIVRU TERMINOLOGY VALIDATION")
        print("="*60)
        
        # 1. Check terminology files exist
        self.check_terminology_files()
        
        # 2. Validate cross-references
        self.validate_cross_references()
        
        # 3. Check for bare "forward" usage
        violations = self.check_bare_forward_usage()
        
        if violations:
            self.warnings.append(
                f"Found bare 'forward' usage in {len(violations)} file(s). "
                "Consider using prefixed terms: field_forward, causal_backward, nn_forward, siren_forward"
            )
        
        # Generate final report
        return self.generate_report()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate HegriVRU terminology system")
    parser.add_argument("--check-code", action="store_true", help="Check code files only")
    parser.add_argument("--check-docs", action="store_true", help="Check docs only")
    parser.add_argument("--root", default=".", help="Root directory (default: current)")
    
    args = parser.parse_args()
    
    validator = TerminologyValidator(root_dir=args.root)
    
    if args.check_code:
        violations = validator.check_bare_forward_usage()
        return 1 if violations else 0
    elif args.check_docs:
        result = validator.check_terminology_files()
        return 0 if result else 1
    else:
        return validator.run_all_checks()


if __name__ == "__main__":
    sys.exit(main())
