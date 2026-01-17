import torchvision
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchmetrics import Accuracy
import numpy as np


class TrainTestNetwork:
    def __init__(self, model):
        self.batch_size = 64
        self.num_classes = 10
        self.learning_rate = 0.01
        self.num_epochs = 5

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(model.parameters(), lr=self.learning_rate, weight_decay=0.005, momentum=0.9)
        self.model = model

    def validate(self, testloader):
        correct, total, val_acc, val_loss = 0, 0, 0, 0

        self.model.eval()

        with torch.no_grad():
            for inputs, labels in testloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (preds == labels).sum().item()

        val_acc = correct / total

        return val_loss, val_acc

    def train(self, trainloader, testloader, progress):
        total, correct, num_batches, train_loss = 0, 0, 0, 0.0
        train_epoch_loss_list, train_epoch_accuracy_list, validate_epoch_loss_list, validate_epoch_accuracy_list = [], [], [], []

        for epoch in range(self.num_epochs):

            running_loss = 0.0

            for i, data in enumerate(trainloader, 0):
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()

                self.optimizer.step()

                running_loss += loss.item()
                train_loss += running_loss
                num_batches += 1

                _, preds = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (preds == labels).sum().item()

                if i % progress == progress - 1:
                    running_loss = 0.0

            train_acc = correct / total
            train_loss /= num_batches

            val_loss, val_acc = self.validate(testloader)

            train_epoch_loss_list.append(train_loss)
            train_epoch_accuracy_list.append(train_acc)
            validate_epoch_loss_list.append(val_loss)
            validate_epoch_accuracy_list.append(val_acc)

            print('progress epoch: [%d] acc: %.3f epoch_train_loss: %.3f epoch_val_loss: %.3f epoch_acc_loss' % (epoch + 1, accuracy, epoch_loss, epo))

            train_loss = 0.0


    def train_test_routine(self, trainloader, testloader, progress, name):
        correct = 0
        total = 0
        epoch_loss = 0.0
        num_batches = 0

        for epoch in range(self.num_epochs):

            running_loss = 0.0

            for i, data in enumerate(trainloader, 0):
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()

                self.optimizer.step()

                running_loss += loss.item()
                epoch_loss += running_loss
                num_batches += 1

                _, preds = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (preds == labels).sum().item()

                if i % progress == progress - 1:
                    running_loss = 0.0

            accuracy = correct / total
            epoch_loss /= num_batches

            print('%s progress epoch: [%d] acc: %.3f epoch_loss: %.3f batches: %d' % (name, epoch + 1, accuracy, epoch_loss, num_batches))

            epoch_loss = 0.0
            num_batches = 0

        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in testloader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (preds == labels).sum().item()

        accuracy = correct / total

        print(f"Test Accuracy: {accuracy:.4f}")


    def execute_train_test(self, trainloader, testloader):
        self.train_test_routine(trainloader, testloader, 200, "Training")


class Alexnet(nn.Module):
    def __init__(self):
        super(Alexnet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, padding=2)

        self.fc1 = nn.Linear(32 * 7 * 7, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        x = self.fc3(x)

        return x

if __name__ == '__main__':

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(torch.cuda.get_device_name(0))
    print("Device: ", device)

    net = Alexnet().to(device)
    train_test_network = TrainTestNetwork(net)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download training set
    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        transform=transform,
        download=True
    )

    # Download test set
    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        transform=transform,
        download=True
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print("Training samples: ", len(train_loader.dataset))
    print("Testing samples: ", len(test_loader.dataset))

    net = Alexnet().to(device)

    train_test_network.execute_train_test(train_loader, test_loader)