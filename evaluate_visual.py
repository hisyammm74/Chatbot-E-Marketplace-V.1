import json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# Set style
plt.style.use('default')
sns.set_palette("husl")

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
print("🔬 EVALUASI MODEL CHATBOT DENGAN VISUALISASI")
print("=" * 70)

# Prepare test data
X_test = []
y_test = []
test_sentences = []

for intent in intents['intents']:
    tag = intent['tag']
    for pattern in intent['patterns']:
        test_sentences.append(pattern)
        sentence = tokenize(pattern)
        bag = bag_of_words(sentence, all_words)
        X_test.append(bag)
        y_test.append(tags.index(tag))

X_test = np.array(X_test)
y_test = np.array(y_test)

# Predict
y_pred = []
with torch.no_grad():
    for i in range(len(X_test)):
        X = torch.from_numpy(X_test[i]).to(device)
        X = X.unsqueeze(0)
        
        output = model(X)
        _, predicted = torch.max(output, dim=1)
        y_pred.append(predicted.item())

y_pred = np.array(y_pred)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\n🎯 METRICS:")
print(f"   Accuracy:     {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   Precision:    {precision_macro:.4f}")
print(f"   Recall:       {recall_macro:.4f}")
print(f"   F1-Score:     {f1_macro:.4f}")
print(f"   F1-Weighted:  {f1_weighted:.4f}")

# Per-class metrics for plotting
per_class_metrics = []
for i, tag in enumerate(tags):
    mask = y_test == i
    if mask.sum() > 0:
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

# Create visualizations
fig = plt.figure(figsize=(20, 12))

# 1. Confusion Matrix
ax1 = plt.subplot(2, 3, 1)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=tags, yticklabels=tags, ax=ax1, cbar_kws={'label': 'Count'})
ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax1.set_ylabel('True Label', fontsize=12)
ax1.set_xlabel('Predicted Label', fontsize=12)
plt.setp(ax1.get_xticklabels(), rotation=45, ha='right', fontsize=8)
plt.setp(ax1.get_yticklabels(), rotation=0, fontsize=8)

# 2. F1-Score per Intent (Bar Chart)
ax2 = plt.subplot(2, 3, 2)
df_metrics = pd.DataFrame(per_class_metrics)
df_metrics = df_metrics.sort_values('f1', ascending=True)
colors = ['#d32f2f' if x < 0.8 else '#fbc02d' if x < 0.9 else '#388e3c' for x in df_metrics['f1']]
ax2.barh(df_metrics['tag'], df_metrics['f1'], color=colors)
ax2.set_xlabel('F1-Score', fontsize=12)
ax2.set_title('F1-Score per Intent', fontsize=14, fontweight='bold')
ax2.axvline(x=0.8, color='orange', linestyle='--', linewidth=1, label='Threshold 0.8')
ax2.axvline(x=0.9, color='green', linestyle='--', linewidth=1, label='Threshold 0.9')
ax2.legend(fontsize=8)
ax2.set_xlim(0, 1.05)
plt.setp(ax2.get_yticklabels(), fontsize=8)

# 3. Precision, Recall, F1 Comparison
ax3 = plt.subplot(2, 3, 3)
x_pos = np.arange(len(df_metrics))
width = 0.25
ax3.bar(x_pos - width, df_metrics['precision'], width, label='Precision', color='#1976d2')
ax3.bar(x_pos, df_metrics['recall'], width, label='Recall', color='#388e3c')
ax3.bar(x_pos + width, df_metrics['f1'], width, label='F1-Score', color='#d32f2f')
ax3.set_ylabel('Score', fontsize=12)
ax3.set_title('Precision, Recall, F1 Comparison', fontsize=14, fontweight='bold')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(df_metrics['tag'], rotation=45, ha='right', fontsize=7)
ax3.legend(fontsize=10)
ax3.set_ylim(0, 1.1)
ax3.grid(axis='y', alpha=0.3)

# 4. Support (Number of samples per intent)
ax4 = plt.subplot(2, 3, 4)
df_support = df_metrics.sort_values('support', ascending=True)
colors_support = plt.cm.viridis(df_support['support'] / df_support['support'].max())
ax4.barh(df_support['tag'], df_support['support'], color=colors_support)
ax4.set_xlabel('Number of Patterns', fontsize=12)
ax4.set_title('Training Patterns per Intent', fontsize=14, fontweight='bold')
plt.setp(ax4.get_yticklabels(), fontsize=8)

# 5. Overall Metrics Pie Chart
ax5 = plt.subplot(2, 3, 5)
metrics_data = [accuracy, 1-accuracy]
colors_pie = ['#4caf50', '#e0e0e0']
explode = (0.1, 0)
ax5.pie(metrics_data, labels=['Correct', 'Incorrect'], autopct='%1.1f%%',
        colors=colors_pie, explode=explode, startangle=90, textprops={'fontsize': 11})
ax5.set_title(f'Overall Accuracy: {accuracy:.2%}', fontsize=14, fontweight='bold')

# 6. Metrics Summary Table
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
summary_data = [
    ['Metric', 'Macro Avg', 'Weighted Avg'],
    ['Precision', f'{precision_macro:.4f}', f'{precision_score(y_test, y_pred, average="weighted", zero_division=0):.4f}'],
    ['Recall', f'{recall_macro:.4f}', f'{recall_score(y_test, y_pred, average="weighted", zero_division=0):.4f}'],
    ['F1-Score', f'{f1_macro:.4f}', f'{f1_weighted:.4f}'],
    ['Accuracy', f'{accuracy:.4f}', f'{accuracy:.4f}']
]
table = ax6.table(cellText=summary_data, cellLoc='center', loc='center',
                  colWidths=[0.4, 0.3, 0.3])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style header row
for i in range(3):
    table[(0, i)].set_facecolor('#1976d2')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style data rows
for i in range(1, 5):
    for j in range(3):
        if j == 0:
            table[(i, j)].set_facecolor('#e3f2fd')
        else:
            table[(i, j)].set_facecolor('#ffffff')

ax6.set_title('Metrics Summary', fontsize=14, fontweight='bold', pad=20)

plt.suptitle('Chatbot Model Evaluation Dashboard', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])

# Save figure
plt.savefig('evaluation_dashboard.png', dpi=300, bbox_inches='tight')
print("\n📊 Dashboard visualisasi disimpan ke 'evaluation_dashboard.png'")

# Show plot
plt.show()

# Print detailed report
print("\n" + "=" * 70)
print("📋 CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(y_test, y_pred, target_names=tags, zero_division=0))

# Find best and worst performing intents
best_intent = max(per_class_metrics, key=lambda x: x['f1'])
worst_intent = min(per_class_metrics, key=lambda x: x['f1'])

print("\n" + "=" * 70)
print("🏆 BEST & WORST PERFORMING INTENTS")
print("=" * 70)
print(f"\n✅ Best: {best_intent['tag']}")
print(f"   F1-Score: {best_intent['f1']:.4f}")
print(f"   Precision: {best_intent['precision']:.4f}")
print(f"   Recall: {best_intent['recall']:.4f}")

print(f"\n⚠️  Worst: {worst_intent['tag']}")
print(f"   F1-Score: {worst_intent['f1']:.4f}")
print(f"   Precision: {worst_intent['precision']:.4f}")
print(f"   Recall: {worst_intent['recall']:.4f}")

print("\n" + "=" * 70)
print("✅ Evaluasi selesai!")
print("=" * 70)