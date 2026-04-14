import csv
import urllib.request
import math

url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/heart.csv"
urllib.request.urlretrieve(url, "heart.csv")

with open('heart.csv', 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    data = []
    for row in reader:
        data.append([float(x) for x in row])

X = [row[:-1] for row in data]
y = [row[-1] for row in data]

means = [sum(col)/len(col) for col in zip(*X)]
stds = [math.sqrt(sum((x - m)**2 for x in col)/len(col)) for m, col in zip(means, zip(*X))]
X_norm = [[(val - m)/s if s > 0 else 0 for val, m, s in zip(row, means, stds)] for row in X]

weights = [0.0] * len(X[0])
bias = 0.0
learning_rate = 0.1
epochs = 1000

for epoch in range(epochs):
    dw = [0.0] * len(weights)
    db = 0.0
    for i in range(len(X_norm)):
        z = sum(w*x for w, x in zip(weights, X_norm[i])) + bias
        sz = max(-100, min(100, z))
        pred = 1.0 / (1.0 + math.exp(-sz))
        err = pred - y[i]
        for j in range(len(weights)):
            dw[j] += err * X_norm[i][j]
        db += err
    for j in range(len(weights)):
        weights[j] -= learning_rate * dw[j] / len(X_norm)
    bias -= learning_rate * db / len(X_norm)

correct = 0
for i in range(len(X_norm)):
    z = sum(w*x for w, x in zip(weights, X_norm[i])) + bias
    pred = 1 if z >= 0 else 0
    if pred == y[i]:
        correct += 1
print(f"Accuracy: {correct/len(X_norm)}")
print(f"Means: {means}")
print(f"Stds: {stds}")
print(f"Weights: {weights}")
print(f"Bias: {bias}")
