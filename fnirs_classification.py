"""
fNIRS-Based Motor Activity Classification using SVM and KNN
AI for Brain Challenge 2025
"""

import numpy as np
import pandas as pd
import os
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy import signal
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')

class fNIRSProcessor:
    """Process fNIRS data and extract features"""
    
    def __init__(self, sampling_freq=10.1725):
        self.fs = sampling_freq
        
    def create_labels(self, n_samples):
        """
        Create labels based on experimental paradigm:
        - Initial rest: 30s (samples 0-304)
        - 10 trials: 10s motor + 20s rest (305-3356)
        - Final rest: 30s (3357-3662)
        Total: 360s = 3662 samples at 10.1725 Hz
        """
        labels = np.zeros(n_samples)
        
        # Skip initial 30s rest (0-304)
        start_idx = int(30 * self.fs)
        
        # 10 trials of 10s motor + 20s rest
        for trial in range(10):
            # Motor activity for 10s
            motor_start = start_idx + trial * int(30 * self.fs)
            motor_end = motor_start + int(10 * self.fs)
            labels[motor_start:motor_end] = 1
            
        return labels
    
    def extract_features(self, data):
        """Extract time-domain and frequency-domain features"""
        features = []
        
        for channel in data.columns:
            signal_data = data[channel].values
            
            # Time-domain features
            features.extend([
                np.mean(signal_data),
                np.std(signal_data),
                np.max(signal_data),
                np.min(signal_data),
                skew(signal_data),
                kurtosis(signal_data),
            ])
            
            # Frequency-domain features
            freqs, psd = signal.periodogram(signal_data, fs=self.fs)
            features.extend([
                np.mean(psd),
                np.max(psd),
                np.sum(psd)
            ])
        
        return np.array(features)
    
    def segment_data(self, data, labels, window_size=3, overlap=0.5):
        """
        Segment data into windows for classification
        window_size: in seconds
        overlap: fraction of overlap (0-1)
        """
        window_samples = int(window_size * self.fs)
        step_samples = int(window_samples * (1 - overlap))
        
        segments = []
        segment_labels = []
        
        for start in range(0, len(data) - window_samples, step_samples):
            end = start + window_samples
            segment = data.iloc[start:end]
            
            # Use majority voting for label
            label = np.round(np.mean(labels[start:end]))
            
            # Extract features from segment
            features = self.extract_features(segment)
            segments.append(features)
            segment_labels.append(label)
        
        return np.array(segments), np.array(segment_labels)


def load_oxy_data(oxy_folder):
    """Load all oxy CSV files from folder"""
    subjects_data = []
    file_names = sorted([f for f in os.listdir(oxy_folder) if f.endswith('.csv')])
    
    print(f"Found {len(file_names)} oxy files")
    
    for file_name in file_names:
        file_path = os.path.join(oxy_folder, file_name)
        try:
            data = pd.read_csv(file_path)
            subjects_data.append(data)
            print(f"Loaded {file_name}: {data.shape}")
        except Exception as e:
            print(f"Error loading {file_name}: {e}")
    
    return subjects_data, file_names


def prepare_dataset(subjects_data, processor):
    """Prepare features and labels for all subjects"""
    all_features = []
    all_labels = []
    subject_ids = []
    
    for i, data in enumerate(subjects_data):
        # Create labels based on paradigm
        labels = processor.create_labels(len(data))
        
        # Segment data and extract features
        features, seg_labels = processor.segment_data(data, labels)
        
        all_features.append(features)
        all_labels.append(seg_labels)
        subject_ids.extend([i] * len(features))
        
        print(f"Subject {i+1}: {features.shape[0]} segments, "
              f"Motor: {np.sum(seg_labels == 1)}, Rest: {np.sum(seg_labels == 0)}")
    
    X = np.vstack(all_features)
    y = np.hstack(all_labels)
    subject_ids = np.array(subject_ids)
    
    return X, y, subject_ids


def train_and_evaluate(X, y, subject_ids):
    """Train and evaluate SVM and KNN with LOSO cross-validation"""
    
    # Initialize classifiers
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    knn_model = KNeighborsClassifier(n_neighbors=5)
    
    # Scalers for each model
    scaler_svm = StandardScaler()
    scaler_knn = StandardScaler()
    
    # Store results
    results = {
        'SVM': {'predictions': [], 'true_labels': []},
        'KNN': {'predictions': [], 'true_labels': []}
    }
    
    # Leave-One-Subject-Out Cross-Validation
    unique_subjects = np.unique(subject_ids)
    print(f"\n{'='*60}")
    print(f"Leave-One-Subject-Out Cross-Validation ({len(unique_subjects)} subjects)")
    print(f"{'='*60}\n")
    
    for subject in unique_subjects:
        # Split data
        test_mask = subject_ids == subject
        train_mask = ~test_mask
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        # SVM
        X_train_svm = scaler_svm.fit_transform(X_train)
        X_test_svm = scaler_svm.transform(X_test)
        svm_model.fit(X_train_svm, y_train)
        svm_pred = svm_model.predict(X_test_svm)
        
        results['SVM']['predictions'].extend(svm_pred)
        results['SVM']['true_labels'].extend(y_test)
        
        # KNN
        X_train_knn = scaler_knn.fit_transform(X_train)
        X_test_knn = scaler_knn.transform(X_test)
        knn_model.fit(X_train_knn, y_train)
        knn_pred = knn_model.predict(X_test_knn)
        
        results['KNN']['predictions'].extend(knn_pred)
        results['KNN']['true_labels'].extend(y_test)
        
        svm_acc = accuracy_score(y_test, svm_pred)
        knn_acc = accuracy_score(y_test, knn_pred)
        
        print(f"Subject {subject+1:2d} - SVM: {svm_acc:.3f} | KNN: {knn_acc:.3f}")
    
    return results


def print_results(results):
    """Print comprehensive results"""
    print(f"\n{'='*60}")
    print("FINAL RESULTS - LOSO Cross-Validation")
    print(f"{'='*60}\n")
    
    for model_name in ['SVM', 'KNN']:
        y_true = np.array(results[model_name]['true_labels'])
        y_pred = np.array(results[model_name]['predictions'])
        
        accuracy = accuracy_score(y_true, y_pred)
        
        print(f"\n{model_name} Results:")
        print(f"{'-'*40}")
        print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred, 
                                   target_names=['Rest', 'Motor Activity'],
                                   digits=4))
        print(f"Confusion Matrix:")
        print(confusion_matrix(y_true, y_pred))
        print()


def main():
    """Main execution function"""
    
    # Configuration
    OXY_FOLDER = "Oxy-files"  # Update this path
    
    print("="*60)
    print("fNIRS Motor Activity Classification")
    print("SVM and KNN Implementation")
    print("="*60)
    
    # Check if folder exists
    if not os.path.exists(OXY_FOLDER):
        print(f"\nERROR: Folder '{OXY_FOLDER}' not found!")
        print("Please update the OXY_FOLDER path in the code.")
        return
    
    # Initialize processor
    processor = fNIRSProcessor()
    
    # Load data
    print("\n[1] Loading data...")
    subjects_data, file_names = load_oxy_data(OXY_FOLDER)
    
    if len(subjects_data) == 0:
        print("No data files found!")
        return
    
    # Prepare dataset
    print("\n[2] Preparing dataset and extracting features...")
    X, y, subject_ids = prepare_dataset(subjects_data, processor)
    
    print(f"\nDataset Summary:")
    print(f"  Total samples: {len(X)}")
    print(f"  Features per sample: {X.shape[1]}")
    print(f"  Motor samples: {np.sum(y == 1)} ({np.sum(y == 1)/len(y)*100:.1f}%)")
    print(f"  Rest samples: {np.sum(y == 0)} ({np.sum(y == 0)/len(y)*100:.1f}%)")
    
    # Train and evaluate
    print("\n[3] Training and evaluating models...")
    results = train_and_evaluate(X, y, subject_ids)
    
    # Print final results
    print_results(results)
    
    print("\n" + "="*60)
    print("Analysis Complete!")
    print("="*60)


if __name__ == "__main__":
    main()