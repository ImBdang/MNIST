from PIL import Image
from SimpleCNN import SimpleCNN
import torch 
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

def mainInit():
    #cau hinh transforms bien doi anh sang tensor va chuan hoa ve khoang -1 1
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    # chuan bi bo du lieu
    trainset = torchvision.datasets.MNIST(root='.', train=True, download=True, transform=transform)
    # dataloader giup quan ly bo du lieu khi train
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
    model = SimpleCNN()
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    return model, loss_function, optimizer, trainloader

def train(epochs, model, loss_function, optimizer, trainloader):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (inputs, labels) in enumerate(trainloader):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if batch_idx % 100 == 99:  
                print(f'Epoch {epoch+1}, Batch {batch_idx+1}, Loss: {running_loss/100:.4f}')
                running_loss = 0.0
    torch.save(model.state_dict(), 'simple_cnn_mnist.pth')
    print("Model saved successfully!")

def test(name, model):
    model.load_state_dict(torch.load('simple_cnn_mnist.pth'))
    model.eval()
    image_path = name
    img = Image.open(image_path).convert('L') 
    transform = transforms.Compose([
        transforms.Resize((28,28)),              
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    img_tensor = transform(img)  
    img_tensor = img_tensor.unsqueeze(0)
    with torch.no_grad():  # tắt tính gradient khi predict
        output = model(img_tensor)  # output shape [1, 10]
        predicted_class = torch.argmax(output, dim=1).item()  # lấy class có xác suất cao nhất
    print(f'Predicted digit: {predicted_class}')


def main():
    model, loss_function, optimizer, trainloader = mainInit()
    # train(10, model, loss_function, optimizer, trainloader)
    test('so1.png', model)

main()

