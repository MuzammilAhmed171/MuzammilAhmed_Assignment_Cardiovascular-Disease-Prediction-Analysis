import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# load csv
df = pd.read_csv('Cardiovascular_Disease_Dataset.csv')

# drop nulls
df.dropna(inplace=True)

# object to numeric
for c in df.columns:
    if df[c].dtype == 'object':
        lbl = LabelEncoder()
        df[c] = lbl.fit_transform(df[c])

# finding target column
target = 'target'
if 'target' not in df.columns:
    target = df.columns[-1]

print("Target is:", target)

X = df.drop(target, axis=1)
Y = df[target]

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=101)

# random forest
clf = RandomForestClassifier()
clf.fit(x_train, y_train)

pred = clf.predict(x_test)

print("Accuracy Score:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

conf = confusion_matrix(y_test, pred)

# saving
with open('cardio_analysis_results.txt', 'w') as f:
    f.write(f"Accuracy: {accuracy_score(y_test, pred)}\n")
    f.write(str(conf))

# graph
sns.heatmap(conf, annot=True, fmt='d', cmap='Reds')
plt.savefig('cardio_confusion_matrix.png')
print("done")
