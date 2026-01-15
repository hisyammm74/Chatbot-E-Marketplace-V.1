import json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# Load intents
with open('intents.json', 'r', encoding='utf-8') as f:
    intents = json.load(f)

# Load trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FILE = "data.pth"
data = torch.load(FILE, weights_only=True)

input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data['all_words']
tags = data['tags']
model_state = data["model_state"]

model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

print("=" * 70)
print("🔬 EVALUASI MODEL CHATBOT - F1 SCORE & METRICS")
print("=" * 70)
print(f"📊 Total tags/intents: {len(tags)}")
print(f"📝 Total vocabulary: {len(all_words)}")
print("=" * 70)

# Prepare test data (menggunakan semua patterns dari intents.json)
X_test = []
y_test = []
test_sentences = []

for intent in intents['intents']:
    tag = intent['tag']
    for pattern in intent['patterns']:
        test_sentences.append(pattern)
        # Tokenize dan buat bag of words
        sentence = tokenize(pattern)
        bag = bag_of_words(sentence, all_words)
        X_test.append(bag)
        y_test.append(tags.index(tag))

X_test = np.array(X_test)
y_test = np.array(y_test)

print(f"\n📋 Total test samples: {len(X_test)}")
print(f"   Jumlah pattern yang akan dievaluasi\n")

# Predict
y_pred = []
with torch.no_grad():
    for i in range(len(X_test)):
        X = torch.from_numpy(X_test[i]).to(device)
        X = X.unsqueeze(0)  # Add batch dimension
        
        output = model(X)
        _, predicted = torch.max(output, dim=1)
        y_pred.append(predicted.item())

y_pred = np.array(y_pred)

# Calculate metrics
print("=" * 70)
print("📊 HASIL EVALUASI")
print("=" * 70)

# Overall metrics
accuracy = accuracy_score(y_test, y_pred)
precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)

precision_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\n🎯 OVERALL METRICS:")
print(f"   Accuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"\n   Macro Average:")
print(f"   - Precision:        {precision_macro:.4f}")
print(f"   - Recall:           {recall_macro:.4f}")
print(f"   - F1-Score:         {f1_macro:.4f}")
print(f"\n   Weighted Average:")
print(f"   - Precision:        {precision_weighted:.4f}")
print(f"   - Recall:           {recall_weighted:.4f}")
print(f"   - F1-Score:         {f1_weighted:.4f}")

# Detailed classification report
print("\n" + "=" * 70)
print("📋 CLASSIFICATION REPORT PER INTENT")
print("=" * 70)
print(classification_report(y_test, y_pred, target_names=tags, zero_division=0))

# Confusion Matrix
print("\n" + "=" * 70)
print("🔢 CONFUSION MATRIX")
print("=" * 70)

cm = confusion_matrix(y_test, y_pred)
print("\nMatriks Konfusi (baris = actual, kolom = predicted):")
print(cm)

# Find misclassified examples
print("\n" + "=" * 70)
print("❌ CONTOH MISCLASSIFICATION (maks 10 contoh)")
print("=" * 70)

misclassified = []
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        misclassified.append({
            'sentence': test_sentences[i],
            'true_tag': tags[y_test[i]],
            'predicted_tag': tags[y_pred[i]]
        })

if misclassified:
    for i, item in enumerate(misclassified[:10], 1):
        print(f"\n{i}. Kalimat: \"{item['sentence']}\"")
        print(f"   Seharusnya: {item['true_tag']}")
        print(f"   Diprediksi: {item['predicted_tag']}")
else:
    print("\n✅ Tidak ada misclassification! Model sempurna!")

# Per-class metrics
print("\n" + "=" * 70)
print("📊 METRICS PER INTENT (sorted by F1-Score)")
print("=" * 70)

per_class_metrics = []
for i, tag in enumerate(tags):
    mask = y_test == i
    if mask.sum() > 0:  # Only if there are samples for this class
        y_test_class = (y_test == i).astype(int)
        y_pred_class = (y_pred == i).astype(int)
        
        precision = precision_score(y_test_class, y_pred_class, zero_division=0)
        recall = recall_score(y_test_class, y_pred_class, zero_division=0)
        f1 = f1_score(y_test_class, y_pred_class, zero_division=0)
        support = mask.sum()
        
        per_class_metrics.append({
            'tag': tag,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        })

# Sort by F1-score
per_class_metrics.sort(key=lambda x: x['f1'], reverse=True)

print(f"\n{'Intent':<25} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Samples':<10}")
print("-" * 70)
for item in per_class_metrics:
    print(f"{item['tag']:<25} {item['precision']:<12.4f} {item['recall']:<12.4f} {item['f1']:<12.4f} {item['support']:<10}")

# Summary
print("\n" + "=" * 70)
print("📈 RINGKASAN")
print("=" * 70)
print(f"\n✅ Intent dengan performa terbaik (F1 > 0.95):")
best_intents = [item for item in per_class_metrics if item['f1'] > 0.95]
if best_intents:
    for item in best_intents:
        print(f"   - {item['tag']}: F1 = {item['f1']:.4f}")
else:
    print("   Tidak ada intent dengan F1 > 0.95")

print(f"\n⚠️  Intent yang perlu ditingkatkan (F1 < 0.80):")
low_intents = [item for item in per_class_metrics if item['f1'] < 0.80]
if low_intents:
    for item in low_intents:
        print(f"   - {item['tag']}: F1 = {item['f1']:.4f}")
else:
    print("   Semua intent memiliki F1 >= 0.80 ✅")

print("\n" + "=" * 70)
print("💡 REKOMENDASI:")
print("=" * 70)
if accuracy >= 0.95:
    print("✅ Model sangat baik! Akurasi >= 95%")
elif accuracy >= 0.90:
    print("✅ Model baik! Akurasi >= 90%")
elif accuracy >= 0.80:
    print("⚠️  Model cukup baik, tapi masih bisa ditingkatkan (80-90%)")
else:
    print("❌ Model perlu perbaikan! Akurasi < 80%")

if low_intents:
    print(f"\n📝 Saran perbaikan:")
    print(f"   1. Tambahkan lebih banyak training patterns untuk intent:")
    for item in low_intents[:5]:
        print(f"      - {item['tag']} (saat ini: {item['support']} patterns)")
    print(f"   2. Pastikan patterns cukup beragam dan representatif")
    print(f"   3. Pertimbangkan untuk menambah epochs atau adjust hyperparameters")

print("\n" + "=" * 70)

# Optional: Save results to file
with open('evaluation_results.txt', 'w', encoding='utf-8') as f:
    f.write("HASIL EVALUASI MODEL CHATBOT\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Macro F1-Score: {f1_macro:.4f}\n")
    f.write(f"Weighted F1-Score: {f1_weighted:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred, target_names=tags, zero_division=0))
    
print("💾 Hasil evaluasi disimpan ke 'evaluation_results.txt'")