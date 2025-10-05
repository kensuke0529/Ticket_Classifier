# Service Ticket Classification Project

## Project Overview

This project implements a **two-stage machine learning pipeline** for automatically classifying IT service tickets. The system first classifies tickets into main categories (Hardware, Network, Database, Software, Inquiry/Help), then provides subcategory classification for hardware tickets.

## Project Plan & Architecture

### 1. **Two-Stage Classification Pipeline**
```
Input Text → Stage 1: Main Category Classification → Stage 2: Hardware Subcategory Classification
```

**Stage 1**: Classifies tickets into 5 main categories:
- Hardware
- Network  
- Database
- Software
- Inquiry/Help

**Stage 2**: For hardware tickets, further classifies into 6 subcategories:
- CPU
- Disk
- Keyboard
- Memory
- Monitor
- Mouse

### 2. **Data Pipeline**
1. **Data Loading**: CSV file with ticket text, category, and subcategory
2. **Data Preprocessing**: Text tokenization, label encoding, train/validation/test split
3. **Model Training**: BERT-based classification models
4. **Model Evaluation**: Comprehensive metrics and error analysis
5. **Model Deployment**: Saved models for inference








## Implementation Details

### **Technologies Used**

#### Core ML Libraries:
- **Transformers (Hugging Face)**: BERT-base-uncased for text classification
- **PyTorch**: Deep learning framework
- **scikit-learn**: Data preprocessing, metrics, and label encoding
- **pandas**: Data manipulation
- **numpy**: Numerical operations

#### Development Environment:
- **Google Colab**: Cloud-based Jupyter notebook environment


### **Data Processing Pipeline**

#### 1. **Data Exploration & Analysis**

- Total samples: ~900 tickets
- Text length: 36-181 characters  
- Categories: 5 main categories with balanced distribution
- Hardware subcategories: 6 types with ~70 samples each

#### 2. **Train/Validation/Test Split**
- train_df (70%) → val_df (15%) → test_df (15%)

#### 3. **Text Preprocessing**
```python
# BERT tokenization implementation (Cell 9)
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

train_encodings = tokenizer(list(train_df['Text']), truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(list(val_df['Text']), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(test_df['Text']), truncation=True, padding=True, max_length=128)
```

### **Model Architecture**

#### **Stage 1: Main Category Classification**
- **Base Model**: BERT-base-uncased
- **Task**: 5-class classification
- **Architecture**: BERT + Classification head
- **Training**: 50 epochs with early stopping 
- **Performance**: 97.78% test accuracy

#### **Stage 2: Hardware Subcategory Classification**
- **Base Model**: BERT-base-uncased 
- **Task**: 6-class classification (hardware subcategories only)
- **Performance**: 95.56% test accuracy

### **Training Implementation**

#### **Custom Dataset Class**
```python
# Custom PyTorch Dataset implementation (Cell 11)
from torch.utils.data import Dataset, DataLoader
import torch

class TicketDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long) # Explicitly cast labels to torch.long
        return item

train_dataset = TicketDataset(train_encodings, train_labels)
val_dataset = TicketDataset(val_encodings, val_labels)
test_dataset = TicketDataset(test_encodings, test_labels)
```


#### **Training Loop Features**
```python
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import numpy as np

# Set up training parameters
num_epochs = 50  
batch_size = 32
patience = 5  # Early stop
best_val_loss = float('inf')
epochs_without_improvement = 0
best_model_state = None

# Training loop with early stopping
for epoch in range(num_epochs):
    # Training phase
    model.train()
    total_loss = 0
    train_preds = []
    train_labels = []

    for batch in tqdm(train_dataloader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs.logits, dim=1)
        train_preds.extend(preds.cpu().numpy())
        train_labels.extend(labels.cpu().numpy())

    # Early stopping logic
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_without_improvement = 0
        best_model_state = model.state_dict().copy()
        print("✓ New best model saved!")
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs")
        break
```

#### **Optimization**
```python
from transformers import AutoModelForSequenceClassification
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_labels = len(le.classes_)
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=num_labels
)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
```


### **Model Performance**

#### **Stage 1 Results (Main Categories)**
```python
test_accuracy = accuracy_score(test_labels, test_preds)
precision, recall, f1, _ = precision_recall_fscore_support(test_labels, test_preds, average='weighted')

print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")
print(f"Test F1-Score: {f1:.4f}")

# Output:
# Test Accuracy: 0.9778
# Test Precision: 0.9778
# Test Recall: 0.9778
# Test F1-Score: 0.9776
```

- Database: 100% precision/recall
- Hardware: 99% precision/recall  
- Inquiry/Help: 97% precision/recall
- Network: 96% precision/recall
- Software: 96% precision/recall

#### **Stage 2 Results (Hardware Subcategories)**
```python
# Hardware subcategory test results (Cell 25)
test_accuracy = accuracy_score(test_labels, test_preds)
precision, recall, f1, _ = precision_recall_fscore_support(test_labels, test_preds, average='weighted')

print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall: {recall:.4f}")
print(f"Test F1-Score: {f1:.4f}")

# Output:
# Test Accuracy: 0.9556
# Test Precision: 0.9590
# Test Recall: 0.9556
# Test F1-Score: 0.9558
```

### **Error Analysis & Model Insights**

#### **Common Misclassifications**
```python
# Error analysis implementation 
import numpy as np

val_labels = np.array(val_labels)
val_preds = np.array(val_preds)

misclassified_idx = np.where(val_labels != val_preds)[0]

for idx in misclassified_idx[:10]:  # show first 10
    print("TEXT:", val_df.iloc[idx]['Text'])
    print("True Label:", le.classes_[val_labels[idx]])
    print("Predicted:", le.classes_[val_preds[idx]])
    print("----")

# Example misclassifications:
# "Non riesco a connettermi alla rete Wi-Fi dopo l'aggiornamento del sistema operativo."
# True Label: Software, Predicted: Network
```

1. **Software vs Hardware**: Updates causing hardware issues
2. **Network vs Hardware**: Network connectivity problems  
3. **Database vs Software**: File system search issues

#### **Model Strengths**
- Excellent performance on clear, specific technical issues
- Strong performance on hardware subcategory classification
- Robust handling of multilingual tickets (Italian/English)

#### **Model Limitations**
- Occasional confusion between related categories
- Some ambiguity in ticket descriptions affects classification

### **Model Deployment**

#### **Inference Function**
```python
# Production inference function (Cell 14)
def predict_text(text):
    model.eval()

    # Tokenize
    encoding = tokenizer(text, truncation=True, padding='max_length',
                        max_length=128, return_tensors='pt')

    # Move to device
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1)

    predicted_label = le.inverse_transform(pred.cpu().numpy())[0]
    confidence = probs[0][pred].item()

    return predicted_label, confidence
```



## Usage Instructions

### **Training the Models**
1. Load your dataset with columns: `Text`, `Category`, `Subcategory`
2. Run the notebook cells in sequence
3. Models will be automatically saved after training

### **Using Trained Models**
```python
# Model loading and inference (Cell 27)
# Load saved model components
model.save_pretrained("./hardware_subcategory_model")
tokenizer.save_pretrained("./hardware_subcategory_model")

# Save the label encoder for hardware subcategories
import pickle
with open('hardware_subcategory_label_encoder.pkl', 'wb') as f:
    pickle.dump(hardware_le, f)

# Save training history/metrics for hardware subcategories
import json
results = {
    'test_accuracy': float(test_accuracy),
    'test_precision': float(precision),
    'test_recall': float(recall),
    'test_f1': float(f1),
    'classes': hardware_le.classes_.tolist()
}
```


### **Expected Input Format**
```python
# Example ticket text
ticket_text = "My computer is running slowly and the hard drive makes noise"
predicted_category, confidence = predict_text(ticket_text)
```

## Project Benefits

1. **Automated Ticket Routing**: Reduces manual classification effort
2. **Improved Response Time**: Faster ticket assignment to correct teams
3. **Consistent Classification**: Eliminates human bias in categorization
4. **Scalable Solution**: Can handle large volumes of tickets
5. **Multilingual Support**: Works with tickets in multiple languages

This project demonstrates a complete end-to-end machine learning pipeline for text classification, from data preprocessing to model deployment, with production-ready code and comprehensive evaluation.
