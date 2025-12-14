"""
Main Entry Point for Scikit-learn Machine Learning Project
==========================================================

Run this file to execute all examples or import specific modules.

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
Year: 2025
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    """Main function to run all examples"""
    print("="*70)
    print("SCIKIT-LEARN MACHINE LEARNING PROJECT")
    print("="*70)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("Year: 2025")
    print("="*70)
    
    print("\nThis project includes the following modules:")
    print("1. Classification Algorithms (src/classification.py)")
    print("2. Regression Models (src/regression.py)")
    print("3. Clustering Techniques (src/clustering.py)")
    print("4. Model Evaluation (src/model_evaluation.py)")
    print("5. Feature Engineering (src/preprocessing.py)")
    print("6. Ensemble Methods (src/ensemble_methods.py)")
    print("7. Dimensionality Reduction (src/dimensionality_reduction.py)")
    print("8. Model Deployment (src/model_deployment.py)")
    
    print("\nTo run specific examples:")
    print("  python src/classification.py")
    print("  python src/regression.py")
    print("  python src/clustering.py")
    print("  python src/model_evaluation.py")
    print("  python src/preprocessing.py")
    print("  python src/ensemble_methods.py")
    print("  python src/dimensionality_reduction.py")
    print("  python src/model_deployment.py")
    
    print("\nOr use Jupyter Notebooks in the notebooks/ directory")
    print("="*70)


if __name__ == "__main__":
    main()

