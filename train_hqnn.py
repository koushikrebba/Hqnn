import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from qiskit.circuit.library import zz_feature_map
from quantum_model import QuantumNeuralNetwork
from hybrid_classifier import HybridClassifier

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------
features = torch.load("features_train.pt")   # shape: (N, 8)
labels = torch.load("labels_train.pt")       # shape: (N,)

print("✅ Data loaded")
print("Features shape:", features.shape)
print("Labels shape:", labels.shape)

# --------------------------------------------------
# 2. BUILD MODELS
# --------------------------------------------------
feature_map = zz_feature_map(
    feature_dimension=8,
    reps=1,
    entanglement="full"
)

qnn = QuantumNeuralNetwork(feature_map, n_qubits=8)
classifier = HybridClassifier(input_dim=1, num_classes=4)

print("✅ Models initialized")

# --------------------------------------------------
# 3. TRAINING SETUP
# --------------------------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    list(qnn.parameters()) + list(classifier.parameters()),
    lr=0.001
)

num_epochs = 10

# --------------------------------------------------
# 4. TRAINING LOOP WITH PROGRESS OUTPUT
# --------------------------------------------------
for epoch in range(num_epochs):
    total_loss = 0.0
    print(f"\n🚀 Starting Epoch {epoch+1}/{num_epochs}")

    for i in range(features.shape[0]):
        optimizer.zero_grad()

        x = features[i].unsqueeze(0)   # (1, 8)
        y = labels[i].unsqueeze(0)     # (1,)

        q_out = qnn(x)                 # (1, 1)
        outputs = classifier(q_out)    # (1, 4)

        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # 🔴 THIS IS THE KEY LINE THAT SHOWS IT IS RUNNING
        if i % 10 == 0:
            print(f"   ⏳ Epoch {epoch+1} | Sample {i}/{features.shape[0]}")

    avg_loss = total_loss / features.shape[0]
    print(f"✅ Epoch {epoch+1} completed | Avg Loss: {avg_loss:.4f}")

print("\n🎉 Training completed successfully!")
