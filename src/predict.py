"""Prediction script for single/batch inference"""

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).parent))

from medinex_architecture import FocalLoss
from config import DATA_CONFIG


class PneumoniaPredictor:
    """Predictor class for pneumonia detection"""
    
    def __init__(self, model_path='models/best_model.h5'):
        self.model_path = Path(model_path)
        self.model = self._load_model()
        self.img_size = DATA_CONFIG['img_size']
        
    def _load_model(self):
        """Load model with custom objects"""
        custom_objects = {
            'FocalLoss': FocalLoss,
            'SqueezeExcite': 'src.medinex_architecture.SqueezeExcite',
            'StochasticDepth': 'src.medinex_architecture.StochasticDepth',
            'MultiScaleDilatedConv': 'src.medinex_architecture.MultiScaleDilatedConv',
            'WindowAttention': 'src.medinex_architecture.WindowAttention',
            'ASPP': 'src.medinex_architecture.ASPP'
        }
        
        return tf.keras.models.load_model(
            str(self.model_path),
            custom_objects=custom_objects
        )
    
    def preprocess(self, img_path):
        """Preprocess image"""
        img = image.load_img(img_path, target_size=self.img_size)
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img, img_array
    
    def predict(self, img_path, mc_dropout=True, n_iterations=10):
        """
        Make prediction with optional Monte Carlo dropout
        
        Returns:
            dict: Prediction results
        """
        original_img, img_array = self.preprocess(img_path)
        
        if mc_dropout:
            # Monte Carlo Dropout for uncertainty
            predictions = []
            for _ in range(n_iterations):
                pred = self.model(img_array, training=True)
                predictions.append(pred[0][0])
            
            mean_pred = np.mean(predictions)
            std_pred = np.std(predictions)
        else:
            mean_pred = self.model.predict(img_array, verbose=0)[0][0]
            std_pred = 0.0
        
        diagnosis = "PNEUMONIA" if mean_pred > 0.5 else "NORMAL"
        confidence = mean_pred if diagnosis == "PNEUMONIA" else 1 - mean_pred
        
        return {
            'diagnosis': diagnosis,
            'confidence': confidence,
            'probability': mean_pred,
            'uncertainty': std_pred,
            'image': original_img
        }
    
    def visualize(self, result, save_path=None):
        """Visualize prediction"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Original image
        axes[0].imshow(result['image'])
        axes[0].set_title('Chest X-Ray', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Prediction bar
        color = '#e74c3c' if result['diagnosis'] == 'PNEUMONIA' else '#2ecc71'
        axes[1].barh(['Prediction'], [result['confidence']], color=color, alpha=0.7)
        axes[1].set_xlim([0, 1])
        axes[1].set_xlabel('Confidence', fontsize=12, fontweight='bold')
        axes[1].set_title(f"Diagnosis: {result['diagnosis']}\n"
                         f"Confidence: {result['confidence']*100:.2f}%\n"
                         f"Uncertainty: ±{result['uncertainty']*100:.2f}%",
                         fontsize=12, fontweight='bold', color=color)
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved to: {save_path}")
        
        plt.show()
        
        return fig


def main():
    parser = argparse.ArgumentParser(description='Pneumonia Detection Prediction')
    parser.add_argument('image_path', type=str, help='Path to X-ray image')
    parser.add_argument('--model', type=str, default='models/best_model.h5',
                       help='Path to model file')
    parser.add_argument('--no-mc', action='store_true',
                       help='Disable Monte Carlo dropout')
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save visualization')
    
    args = parser.parse_args()
    
    # Check image exists
    if not Path(args.image_path).exists():
        print(f"❌ Error: Image not found: {args.image_path}")
        return
    
    # Predict
    print(f"📦 Loading model: {args.model}")
    predictor = PneumoniaPredictor(args.model)
    
    print(f"🔍 Analyzing: {args.image_path}")
    result = predictor.predict(args.image_path, mc_dropout=not args.no_mc)
    
    # Print results
    print("\n" + "=" * 50)
    print("DIAGNOSIS RESULT")
    print("=" * 50)
    print(f"Diagnosis:   {result['diagnosis']}")
    print(f"Confidence:  {result['confidence']*100:.2f}%")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Uncertainty: ±{result['uncertainty']*100:.2f}%")
    print("=" * 50)
    
    # Visualize
    predictor.visualize(result, save_path=args.save)


if __name__ == "__main__":
    main()