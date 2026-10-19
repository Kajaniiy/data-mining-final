import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset
from torchvision import models
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score, 
                             calinski_harabasz_score, homogeneity_score, 
                             completeness_score, v_measure_score, confusion_matrix,
                             accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report)
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import time


# Step 1: Device configuration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Step 2: Load CIFAR-10 (point to parent directory of cifar-10-batches-py)
train_dataset = datasets.CIFAR10(root='./', train=True, download=False, transform=transform)
test_dataset = datasets.CIFAR10(root='./', train=False, download=False, transform=transform)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Step 3: Load DenseNet121 for feature extraction
densenet = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
densenet.to(device)
densenet.eval()

# Feature extractor (remove classifier)
feature_extractor = nn.Sequential(*list(densenet.children())[:-1])

# Feature Extraction
def extract_features(loader, model):
    features = []
    labels = []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            output = model(imgs)
            output = output.view(output.size(0), -1)
            features.append(output.cpu())
            labels.append(targets)
    features = torch.cat(features)
    labels = torch.cat(labels)
    return features, labels

print("Extracting train features...")
train_features, train_labels = extract_features(train_loader, feature_extractor)

print("Extracting test features...")
test_features, test_labels = extract_features(test_loader, feature_extractor)

print(f"Train features shape: {train_features.shape}")
print(f"Test features shape: {test_features.shape}")

# Step 4: Clustering

# Normalize features (I used standadrd scalar for efficiency instead of creating own function again)
scaler = StandardScaler()
train_features_norm = scaler.fit_transform(train_features.numpy())
test_features_norm = scaler.transform(test_features.numpy())

# Apply PCA for dimensionality reduction
pca = PCA(n_components=50)
train_features_reduced = pca.fit_transform(train_features_norm)
test_features_reduced = pca.transform(test_features_norm)

# Calculate explained variance for each PC
explained_variance_ratio = pca.explained_variance_ratio_
print("Explained variance ratio of each PC:", explained_variance_ratio)

# Calculate cumulative explained variance
cumulative_explained_variance = np.cumsum(explained_variance_ratio)
print("Cumulative explained variance:", cumulative_explained_variance)

# Optionally, check how much variance the 50 PCs retain
print(f"Total variance retained by 50 PCs: {cumulative_explained_variance[-1]*100:.2f}%")

print(f"Features reduced from {train_features_norm.shape[1]} to {train_features_reduced.shape[1]} dimensions")

# Apply K-Means with k=10 (CIFAR-10 has 10 classes)
# I am using K-mean for braoder clustering as CIFAR has 10 classes 
num_clusters = 10
kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(train_features_reduced)

# Metrics 
silhouette = silhouette_score(train_features_reduced, cluster_labels)
print(f"Silhouette Score: {silhouette:.4f}")

db_index = davies_bouldin_score(train_features_reduced, cluster_labels)
print(f"Davies-Bouldin Index: {db_index:.4f}")

ch_index = calinski_harabasz_score(train_features_reduced, cluster_labels)
print(f"Calinski-Harabasz Index: {ch_index:.4f}")

true_labels = train_labels.numpy()
homogeneity = homogeneity_score(true_labels, cluster_labels)
completeness = completeness_score(true_labels, cluster_labels)
v_measure = v_measure_score(true_labels, cluster_labels)

print(f"\nHomogeneity Score: {homogeneity:.4f}")
print(f"Completeness Score: {completeness:.4f}")
print(f"V-Measure Score: {v_measure:.4f} ")

# 5. Cluster sizes
print(f"\nCluster Sizes:")
for cluster_id in range(num_clusters):
    size = np.sum(cluster_labels == cluster_id)
    print(f"  Cluster {cluster_id}: {size} points")

# t-SNE for visualiztion
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
features_2d = tsne.fit_transform(train_features_reduced)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

scatter1 = axes[0].scatter(features_2d[:, 0], features_2d[:, 1], 
                           c=cluster_labels, cmap='tab10', alpha=0.6, s=20)
axes[0].set_title('t-SNE: Predicted Clusters (K-Means)')
axes[0].set_xlabel('t-SNE Dimension 1')
axes[0].set_ylabel('t-SNE Dimension 2')
plt.colorbar(scatter1, ax=axes[0], label='Cluster ID')

scatter2 = axes[1].scatter(features_2d[:, 0], features_2d[:, 1], 
                           c=true_labels, cmap='tab10', alpha=0.6, s=20)
axes[1].set_title('t-SNE: True Labels (CIFAR-10)')
axes[1].set_xlabel('t-SNE Dimension 1')
axes[1].set_ylabel('t-SNE Dimension 2')
plt.colorbar(scatter2, ax=axes[1], label='True Class')

plt.tight_layout()
plt.savefig('cifar10_clustering.png', dpi=150)
plt.show()

#Step 5: Classification

# Convert PCA features to tensors (instead of full features)
train_features_tensor = torch.from_numpy(train_features_reduced).float()
test_features_tensor = torch.from_numpy(test_features_reduced).float()
train_labels_tensor = torch.from_numpy(train_labels.numpy()).long()
test_labels_tensor = torch.from_numpy(test_labels.numpy()).long()

train_dataset = TensorDataset(train_features_tensor, train_labels_tensor)
test_dataset = TensorDataset(test_features_tensor, test_labels_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

#Method 1: Linear classifier

class LinearClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(input_dim, num_classes)
    
    def forward(self, x):
        return self.fc(x)

model = LinearClassifier(input_dim=train_features_reduced.shape[1], num_classes=10)
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training
num_epochs = 10
train_losses = []
train_accs = []

start_time = time.time()

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    
    for feats, labels in train_loader:
        feats, labels = feats.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(feats)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * feats.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = correct / len(train_loader.dataset)
    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}")

training_time = time.time() - start_time
print(f"Total training time: {training_time:.2f} seconds")

# Testing
model.eval()
true_labels_test = test_labels.numpy()
pred_labels_linear = []

with torch.no_grad():
    for feats, labels in test_loader:
        feats = feats.to(device)
        outputs = model(feats)
        pred_labels_linear.extend(outputs.argmax(1).cpu().numpy())

pred_labels_linear = np.array(pred_labels_linear)

# Metrics
acc_linear = accuracy_score(true_labels_test, pred_labels_linear)
prec_linear = precision_score(true_labels_test, pred_labels_linear, average='weighted', zero_division=0)
recall_linear = recall_score(true_labels_test, pred_labels_linear, average='weighted', zero_division=0)
f1_linear = f1_score(true_labels_test, pred_labels_linear, average='weighted', zero_division=0)

print(f"\nTEST RESULTS:")
print(f"Accuracy:  {acc_linear:.4f}")
print(f"Precision: {prec_linear:.4f}")
print(f"Recall:    {recall_linear:.4f}")
print(f"F1 Score:  {f1_linear:.4f}")
print(f"Training Time: {training_time:.2f} seconds")

# Confusion Matrix
cm_linear = confusion_matrix(true_labels_test, pred_labels_linear)

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm_linear, cmap='Blues')
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title('Linear Classifier (PCA): Confusion Matrix')
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig('cifar_linear_confusion_matrix.png', dpi=150)
plt.show()

# Classification Report
print("\nDETAILED CLASSIFICATION REPORT (Linear Classifier):")
print(classification_report(true_labels_test, pred_labels_linear))

#Method 2: KNN

start_time = time.time()
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(train_features_reduced, train_labels.numpy())
knn_time = time.time() - start_time

pred_labels_knn = knn.predict(test_features_reduced)

acc_knn = accuracy_score(true_labels_test, pred_labels_knn)
prec_knn = precision_score(true_labels_test, pred_labels_knn, average='weighted', zero_division=0)
recall_knn = recall_score(true_labels_test, pred_labels_knn, average='weighted', zero_division=0)
f1_knn = f1_score(true_labels_test, pred_labels_knn, average='weighted', zero_division=0)

print(f"Accuracy:  {acc_knn:.4f}")
print(f"Precision: {prec_knn:.4f}")
print(f"Recall:    {recall_knn:.4f}")
print(f"F1 Score:  {f1_knn:.4f}")
print(f"Training Time: {knn_time:.2f} seconds")

cm_knn = confusion_matrix(true_labels_test, pred_labels_knn)

#Method 3: SVM

start_time = time.time()
svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm.fit(train_features_reduced, train_labels.numpy())
svm_time = time.time() - start_time

pred_labels_svm = svm.predict(test_features_reduced)

acc_svm = accuracy_score(true_labels_test, pred_labels_svm)
prec_svm = precision_score(true_labels_test, pred_labels_svm, average='weighted', zero_division=0)
recall_svm = recall_score(true_labels_test, pred_labels_svm, average='weighted', zero_division=0)
f1_svm = f1_score(true_labels_test, pred_labels_svm, average='weighted', zero_division=0)

print(f"Accuracy:  {acc_svm:.4f}")
print(f"Precision: {prec_svm:.4f}")
print(f"Recall:    {recall_svm:.4f}")
print(f"F1 Score:  {f1_svm:.4f}")
print(f"Training Time: {svm_time:.2f} seconds")

cm_svm = confusion_matrix(true_labels_test, pred_labels_svm)

# Comparing all three methods

comparison_data = {
    'Classifier': ['Linear Layer', 'KNN (k=5)', 'SVM (RBF)'],
    'Accuracy': [acc_linear, acc_knn, acc_svm],
    'Precision': [prec_linear, prec_knn, prec_svm],
    'Recall': [recall_linear, recall_knn, recall_svm],
    'F1 Score': [f1_linear, f1_knn, f1_svm],
    'Training Time (s)': [training_time, knn_time, svm_time]
}

print(f"\n{'Classifier':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12} {'Train Time':<12}")
print("-" * 88)
for i in range(3):
    print(f"{comparison_data['Classifier'][i]:<20} {comparison_data['Accuracy'][i]:<12.4f} "
          f"{comparison_data['Precision'][i]:<12.4f} {comparison_data['Recall'][i]:<12.4f} "
          f"{comparison_data['F1 Score'][i]:<12.4f} {comparison_data['Training Time (s)'][i]:<12.2f}")

# Visualization: Accuracy Comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Accuracy
axes[0, 0].bar(comparison_data['Classifier'], comparison_data['Accuracy'], color=['blue', 'green', 'red'])
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].set_title('Accuracy Comparison')
axes[0, 0].set_ylim([0, 1])

# Precision
axes[0, 1].bar(comparison_data['Classifier'], comparison_data['Precision'], color=['blue', 'green', 'red'])
axes[0, 1].set_ylabel('Precision')
axes[0, 1].set_title('Precision Comparison')
axes[0, 1].set_ylim([0, 1])

# Recall
axes[1, 0].bar(comparison_data['Classifier'], comparison_data['Recall'], color=['blue', 'green', 'red'])
axes[1, 0].set_ylabel('Recall')
axes[1, 0].set_title('Recall Comparison')
axes[1, 0].set_ylim([0, 1])

# F1 Score
axes[1, 1].bar(comparison_data['Classifier'], comparison_data['F1 Score'], color=['blue', 'green', 'red'])
axes[1, 1].set_ylabel('F1 Score')
axes[1, 1].set_title('F1 Score Comparison')
axes[1, 1].set_ylim([0, 1])

plt.tight_layout()
plt.savefig('cifar_classifier_comparison.png', dpi=150)
plt.show()

# Confusion matrices side-by-side
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (cm, title) in enumerate([(cm_linear, 'Linear'), (cm_knn, 'KNN'), (cm_svm, 'SVM')]):
    im = axes[idx].imshow(cm, cmap='Blues')
    axes[idx].set_xlabel('Predicted Label')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_title(f'{title} Classifier (PCA): Confusion Matrix')
    plt.colorbar(im, ax=axes[idx])

plt.tight_layout()
plt.savefig('cifar_all_confusion_matrices.png', dpi=150)
plt.show()