import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


class Perceptron(nn.Module):
    def __init__(self):
        super(Perceptron, self).__init__()

        self.linear_layer = nn.Linear(2, 1)

    def forward(self, X):
        return self.linear_layer(X)


df = pd.read_csv('placements.csv')
X = df.drop('Placement', axis=1)
y = df[['Placement']]

X_mean = X.mean()
X_std = X.std()
X_normalised = (X - X_mean) / X_std

X_tensor = torch.tensor(X_normalised.values, dtype=torch.float32)
y_tensor = torch.tensor(y.values, dtype=torch.float32)

model = Perceptron()
criterion = nn.BCEWithLogitsLoss()
optimiser = optim.SGD(model.parameters(), lr=0.001)

epochs = 1000
for epoch in range(epochs):

    optimiser.zero_grad()

    y_pred = model(X_tensor)

    loss = criterion(y_tensor, y_pred)

    loss.backward()
    optimiser.step()

for i in range(10):
    probability = torch.sigmoid(model(X_tensor[i])).item()
    if probability >= 0.5:
        print('prediction: 1')
    else:
        print('prediction: 0')

