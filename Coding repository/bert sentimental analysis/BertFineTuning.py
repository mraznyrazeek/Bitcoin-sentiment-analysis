import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Raed the sample data CSV
df = pd.read_csv('random_sampled_dataset.csv')

# Label encoding for sentiment labels
label_encoder = LabelEncoder()
df['vader_sentiment_label'] = label_encoder.fit_transform(df['vader_sentiment_label'])

# Load a Model varient and clasify tokenizer
model_name = "bert-base-uncased" 
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3)  

# Split the data into train, validation, and test
X = df['heading'].values
y = df['vader_sentiment_label'].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Tokenize the data
tokenized_train = tokenizer(X_train.tolist(), truncation=True, padding=True, return_tensors='pt', max_length=128)
tokenized_val = tokenizer(X_val.tolist(), truncation=True, padding=True, return_tensors='pt', max_length=128)
tokenized_test = tokenizer(X_test.tolist(), truncation=True, padding=True, return_tensors='pt', max_length=128)

# Convert labels to tensors with dtype=torch.long
labels_train = torch.tensor(y_train, dtype=torch.long)
labels_val = torch.tensor(y_val, dtype=torch.long)
labels_test = torch.tensor(y_test, dtype=torch.long)

# Create data loaders
train_dataset = TensorDataset(tokenized_train['input_ids'], tokenized_train['attention_mask'], labels_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = TensorDataset(tokenized_val['input_ids'], tokenized_val['attention_mask'], labels_val)
val_loader = DataLoader(val_dataset, batch_size=32)

# Model training setup
optimizer = AdamW(model.parameters(), lr=1e-5)
num_epochs = 3

# Store the training statistics in list
train_losses = []
val_accuracies = []

# Store confusion matrix
classification_reports = []
confusion_matrices = []

# Model tarining
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids, attention_mask, labels = batch
        input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss) 
    
    # Setup the model on the validation set
    model.eval()
    val_preds = []
    with torch.no_grad():
        for batch in val_loader:
            input_ids, attention_mask, _ = batch
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            val_preds.extend(logits.argmax(dim=1).cpu().numpy())
    
    # Accuracy calculation
    val_accuracy = accuracy_score(labels_val.numpy(), val_preds)
    val_accuracies.append(val_accuracy)

    # Create clasification report 
    class_report = classification_report(labels_val.numpy(), val_preds, target_names=label_encoder.classes_)
    classification_reports.append(class_report)

    # Create confusion matrix
    conf_matrix = confusion_matrix(labels_val.numpy(), val_preds)
    confusion_matrices.append(conf_matrix)

    print(f"Epoch {epoch + 1}/{num_epochs}, Average Loss: {avg_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")

# Save the trained model 
output_dir = 'bert_sentiment_model'
os.makedirs(output_dir, exist_ok=True)
model.save_pretrained(output_dir)

# Visualize training loss and validation accuracy
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss', marker='o')
plt.xlabel('Epochs')
plt.ylabel('Training Loss')
plt.title('Training Loss Over Epochs')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(range(1, num_epochs + 1), val_accuracies, label='Validation Accuracy', marker='o', color='orange')
plt.xlabel('Epochs')
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy Over Epochs')
plt.legend()

plt.tight_layout()
plt.show()

# Visualize classification report and confusion matrix
for epoch, (class_report, conf_matrix) in enumerate(zip(classification_reports, confusion_matrices), start=1):
    print(f"Epoch {epoch}/{num_epochs} - Classification Report:")
    print(class_report)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - Epoch {epoch}')
    plt.show()
