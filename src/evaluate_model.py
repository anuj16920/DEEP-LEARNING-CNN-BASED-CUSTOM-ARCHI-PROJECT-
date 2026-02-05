"""Comprehensive Model Evaluation"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    average_precision_score
)
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_CONFIG, get_data_paths
from medinex_architecture import FocalLoss
from data_preprocessing import get_data_generators


class ModelEvaluator:
    """Comprehensive evaluation of trained model"""
    
    def __init__(self, model_path='best_model.h5'):
        self.model_path = Path('models') / model_path
        self.model = None
        self.test_generator = None
        self.y_true = None
        self.y_pred = None
        self.y_pred_prob = None
        
    def load_model(self):
        """Load trained model with custom objects"""
        print(f"📦 Loading model from {self.model_path}")
        
        custom_objects = {
            'FocalLoss': FocalLoss,
            'SqueezeExcite': 'src.medinex_architecture.SqueezeExcite',
            'StochasticDepth': 'src.medinex_architecture.StochasticDepth',
            'MultiScaleDilatedConv': 'src.medinex_architecture.MultiScaleDilatedConv',
            'WindowAttention': 'src.medinex_architecture.WindowAttention',
            'ASPP': 'src.medinex_architecture.ASPP'
        }
        
        self.model = tf.keras.models.load_model(
            str(self.model_path),
            custom_objects=custom_objects
        )
        print("✅ Model loaded successfully")
        
    def prepare_data(self):
        """Prepare test data"""
        data_paths = get_data_paths()
        _, _, self.test_generator, _ = get_data_generators(
            data_paths,
            img_size=DATA_CONFIG['img_size'],
            batch_size=DATA_CONFIG['batch_size']
        )
        
    def predict(self):
        """Generate predictions"""
        print("\n🔮 Generating predictions...")
        
        self.y_pred_prob = self.model.predict(
            self.test_generator,
            steps=len(self.test_generator),
            verbose=1
        ).flatten()
        
        self.y_pred = (self.y_pred_prob > 0.5).astype(int)
        self.y_true = self.test_generator.classes
        
        print(f"✅ Predictions generated for {len(self.y_true)} samples")
        
    def plot_confusion_matrix(self):
        """Plot and save confusion matrix"""
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['NORMAL', 'PNEUMONIA'],
                   yticklabels=['NORMAL', 'PNEUMONIA'],
                   annot_kws={'size': 16, 'weight': 'bold'})
        
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        
        # Add metrics text
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        plt.text(0.5, -0.1, f'Accuracy: {accuracy:.2%}', 
                transform=plt.gca().transAxes, 
                ha='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✅ Confusion matrix saved")
        plt.close()
        
        return cm
    
    def plot_roc_curve(self):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(self.y_true, self.y_pred_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='#e74c3c', lw=3,
                label=f'ROC Curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--',
                label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
        plt.title('ROC Curve', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/roc_curve.png', dpi=300, bbox_inches='tight')
        print("✅ ROC curve saved")
        plt.close()
        
        return roc_auc
    
    def plot_pr_curve(self):
        """Plot Precision-Recall curve"""
        precision, recall, _ = precision_recall_curve(self.y_true, self.y_pred_prob)
        pr_auc = average_precision_score(self.y_true, self.y_pred_prob)
        
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, color='#3498db', lw=3,
                label=f'PR Curve (AP = {pr_auc:.4f})')
        
        plt.xlabel('Recall', fontsize=14, fontweight='bold')
        plt.ylabel('Precision', fontsize=14, fontweight='bold')
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc='lower left', fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/precision_recall_curve.png', dpi=300, bbox_inches='tight')
        print("✅ PR curve saved")
        plt.close()
        
        return pr_auc
    
    def generate_report(self):
        """Generate comprehensive classification report"""
        report = classification_report(
            self.y_true,
            self.y_pred,
            target_names=['NORMAL', 'PNEUMONIA'],
            digits=4
        )
        
        print("\n" + "=" * 70)
        print("CLASSIFICATION REPORT")
        print("=" * 70)
        print(report)
        print("=" * 70)
        
        # Save to file
        with open('results/classification_report.txt', 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("MEDINET-X CLASSIFICATION REPORT\n")
            f.write("=" * 70 + "\n\n")
            f.write(report)
            f.write("\n" + "=" * 70 + "\n")
            
            # Additional metrics
            cm = confusion_matrix(self.y_true, self.y_pred)
            tn, fp, fn, tp = cm.ravel()
            
            f.write(f"\nDetailed Metrics:\n")
            f.write(f"  True Negatives (TN):  {tn}\n")
            f.write(f"  False Positives (FP): {fp}\n")
            f.write(f"  False Negatives (FN): {fn}\n")
            f.write(f"  True Positives (TP):  {tp}\n")
            f.write(f"\n")
            f.write(f"  Sensitivity (Recall): {tp/(tp+fn):.4f}\n")
            f.write(f"  Specificity:          {tn/(tn+fp):.4f}\n")
            f.write(f"  Precision:            {tp/(tp+fp):.4f}\n")
            f.write(f"  F1-Score:             {2*tp/(2*tp+fp+fn):.4f}\n")
            
        print("✅ Classification report saved")
        
    def analyze_misclassifications(self, num_samples=8):
        """Analyze and visualize misclassified samples"""
        misclassified = np.where(self.y_true != self.y_pred)[0]
        
        print(f"\n📊 Misclassification Analysis:")
        print(f"   Total misclassified: {len(misclassified)}/{len(self.y_true)}")
        
        cm = confusion_matrix(self.y_true, self.y_pred)
        tn, fp, fn, tp = cm.ravel()
        print(f"   False Positives (Normal→Pneumonia): {fp}")
        print(f"   False Negatives (Pneumonia→Normal): {fn}")
        
        # Get file paths
        filepaths = self.test_generator.filepaths
        
        # Visualize misclassified
        if len(misclassified) > 0:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes = axes.flatten()
            
            for idx, ax in zip(misclassified[:num_samples], axes):
                img_path = filepaths[idx]
                img = plt.imread(img_path)
                
                true_label = 'PNEUMONIA' if self.y_true[idx] == 1 else 'NORMAL'
                pred_label = 'PNEUMONIA' if self.y_pred[idx] == 1 else 'NORMAL'
                confidence = self.y_pred_prob[idx] if self.y_pred[idx] == 1 else 1 - self.y_pred_prob[idx]
                
                ax.imshow(img, cmap='gray')
                ax.set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2%}',
                           fontsize=10, color='red' if true_label != pred_label else 'green')
                ax.axis('off')
            
            plt.suptitle('Misclassified Samples', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('results/misclassified_samples.png', dpi=300, bbox_inches='tight')
            print("✅ Misclassified samples visualization saved")
            plt.close()
    
    def run_evaluation(self):
        """Run complete evaluation pipeline"""
        print("""
        ╔══════════════════════════════════════════════════════════════════╗
        ║              MEDINET-X MODEL EVALUATION                         ║
        ╚══════════════════════════════════════════════════════════════════╝
        """)
        
        self.load_model()
        self.prepare_data()
        self.predict()
        
        self.plot_confusion_matrix()
        self.plot_roc_curve()
        self.plot_pr_curve()
        self.generate_report()
        self.analyze_misclassifications()
        
        print("""
        ╔══════════════════════════════════════════════════════════════════╗
        ║                 ✅ EVALUATION COMPLETE                           ║
        ╚══════════════════════════════════════════════════════════════════╝
        """)


def main():
    evaluator = ModelEvaluator()
    evaluator.run_evaluation()


if __name__ == "__main__":
    main()