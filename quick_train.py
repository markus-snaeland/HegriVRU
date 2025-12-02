"""
Quick training script to generate a checkpoint for the debugger.
Trains for just 100 epochs to get a model for comparison testing.
"""

import subprocess
import sys

print("="*60)
print("  Quick Training: Hopfield-SIREN Model")
print("="*60)
print("\nThis will train for 100 epochs to generate a checkpoint")
print("for testing in the debugger.\n")

response = input("Start training? [Y/n]: ").strip().lower()

if response != 'n':
    print("\n🚀 Starting training...\n")
    subprocess.run([sys.executable, "train_hologram_v2.py", "--epochs", "100"])
    print("\n✅ Training complete!")
    print("\n📊 To visualize results:")
    print("   python debug_hopfield_simple.py")
    print("\nThe debugger will auto-load the latest checkpoint.")
else:
    print("Cancelled.")
