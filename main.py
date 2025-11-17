# main.py
import torch
import torch.nn as nn
import torch.optim as optim
import Preprocess as pre
import models2 as models
from torchvision.models import alexnet, AlexNet_Weights
from torchvision.models import resnet18, ResNet18_Weights

def evaluate(model, val_loader, criterion, device, binary=False, silent=False):
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # Loss
            loss = criterion(outputs, labels.float().unsqueeze(1) if binary else labels)

            # Predictions
            if binary:
                predicted = (outputs > 0.5).int()
            else:
                _, predicted = torch.max(outputs, 1)

            val_loss += loss.item()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    avg_loss = val_loss / len(val_loader)

    if not silent:
        print(f"Validation Loss: {avg_loss:.4f} | Validation Accuracy: {accuracy:.2f}%")
    return avg_loss, accuracy


def train(model, train_loader, optimizer, criterion, device, epochs=10, binary=False):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            # Loss
            loss = criterion(outputs, labels.float().unsqueeze(1) if binary else labels)

            # Predictions
            if binary:
                predicted = (outputs > 0.5).int()
            else:
                _, predicted = torch.max(outputs, 1)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        print(f'Epoch {epoch+1}/{epochs} | Loss: {running_loss / len(train_loader):.4f} | Accuracy: {accuracy:.2f}%')


def save_accuracy(file, accuracy):
    """Save model accuracy to text file."""
    with open(file, "w") as f:
        f.write(str(accuracy))


def main():
    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    # Dataset Path
    path_to_data = "/Users/mbalu/PFSDPROJECT1/DeepLearning /SkillProjectDataset"

    # Dataset (224x224)
    train_loader, test_loader, classes = pre.load_data(data_dir=path_to_data, batch_size=32)
    num_classes = len(classes)

    print(f"\nNumber of classes: {num_classes}")
    print(f"Class names: {classes}\n")
    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}\n")
    print("\nDisplaying sample images...")
    pre.visualize_data(train_loader, classes)

    # Menu
    print("\nChoose a model to train:")
    print("1. Binary Classifier (ONLY if dataset has 2 classes)")
    print("2. Multi-Class Classifier")
    print("3. CNN Classifier")
    print("4. CNN with Regularization")
    print("5. VGG16 Transfer Learning")
    print("6. AlexNet Transfer Learning")
    print("7. Encoder + ResNet")

    choice = input("Enter your choice (1/2/3/4/5/6/7): ")

    # ---------- 1. Binary Classifier ----------
    if choice == "1":
        if num_classes != 2:
            print(f"\n[!] Binary Classifier requires exactly 2 classes, but you have {num_classes}.")
            return

        print("\n----> Training Binary Classifier <----")
        model = models.BinaryClassifier().to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.BCELoss()

        train(model, train_loader, optimizer, criterion, device, epochs=10, binary=True)
        _, acc = evaluate(model, test_loader, criterion, device, binary=True)

        torch.save(model.state_dict(), "model_1_binary.pth")
        save_accuracy("model_1_binary_acc.txt", acc)

        print("✅ Saved model_1_binary.pth and accuracy file")

    # ---------- 2. Multi-class ----------
    elif choice == "2":
        print("\n----> Training Multi-Class Classifier <----")
        model = models.MultiClassClassifier(num_classes=num_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train(model, train_loader, optimizer, criterion, device)
        _, acc = evaluate(model, test_loader, criterion, device)

        torch.save(model.state_dict(), "model_2_multiclass.pth")
        save_accuracy("model_2_multiclass_acc.txt", acc)

        print("✅ Saved model_2_multiclass.pth and accuracy file")

    # ---------- 3. CNN ----------
    elif choice == "3":
        print("\n----> Training CNN Classifier <----")
        model = models.CNNClassifier(num_classes=num_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train(model, train_loader, optimizer, criterion, device)
        _, acc = evaluate(model, test_loader, criterion, device)

        # Visualize CNN Filters
        sample_image, _ = next(iter(train_loader))
        sample_image = sample_image[0].unsqueeze(0).to(device)
        models.visualize_layer_outputs(model, sample_image)

        torch.save(model.state_dict(), "model_3_cnn.pth")
        save_accuracy("model_3_cnn_acc.txt", acc)

        print("✅ Saved model_3_cnn.pth and accuracy file")

    # ---------- 4. CNN + Regularization ----------
    elif choice == "4":
        print("\n----> Training CNN Classifier with Regularization <----")
        model = models.CNNClassifier_with_regularization(num_classes=num_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        train(model, train_loader, optimizer, criterion, device)
        _, acc = evaluate(model, test_loader, criterion, device)

        torch.save(model.state_dict(), "model_4_cnn_reg.pth")
        save_accuracy("model_4_cnn_reg_acc.txt", acc)

        print("✅ Saved model_4_cnn_reg.pth and accuracy file")

    # ---------- 5. VGG ----------
    elif choice == "5":
        print("\n|| Preparing data for VGG Model (224x224) ||")
        train_loader, test_loader, classes = pre.load_data(path_to_data, batch_size=32)
        num_classes = len(classes)

        vgg_model = models.VGGClassifier(num_classes).to(device)
        optimizer = optim.Adam(vgg_model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train(vgg_model, train_loader, optimizer, criterion, device)
        _, acc = evaluate(vgg_model, test_loader, criterion, device)

        torch.save(vgg_model.state_dict(), "model_5_vgg.pth")
        save_accuracy("model_5_vgg_acc.txt", acc)

        print("✅ Saved model_5_vgg.pth and accuracy file")

    # ---------- 6. AlexNet ----------
    elif choice == "6":
        print("\n|| Preparing data for AlexNet (224x224) ||")
        train_loader, test_loader, classes = pre.load_data(path_to_data, batch_size=32)
        num_classes = len(classes)

        alex = models.AlexClassifier(num_classes).to(device)
        optimizer = optim.Adam(alex.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train(alex, train_loader, optimizer, criterion, device)
        _, acc = evaluate(alex, test_loader, criterion, device)

        torch.save(alex.state_dict(), "model_6_alexnet.pth")
        save_accuracy("model_6_alexnet_acc.txt", acc)

        print("✅ Saved model_6_alexnet.pth and accuracy file")

    # ---------- 7. AutoEncoder + ResNet ----------
    elif choice == "7":
        print("\nPreparing Autoencoder and ResNet...")

        # 1️⃣ CREATE AUTOENCODER
        autoencoder = models.AutoEncoder(encoded_dim=256).to(device)

        # 2️⃣ TRAIN AUTOENCODER ALONE
        ae_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=0.001)
        ae_criterion = nn.MSELoss()

        print("\nTraining AutoEncoder first...")

        autoencoder.train()
        for epoch in range(5):  # train AE for 5 epochs
            ae_loss = 0
            for imgs, _ in train_loader:
                imgs = imgs.to(device)

                ae_optimizer.zero_grad()
                encoded, decoded = autoencoder(imgs)

                loss = ae_criterion(decoded, imgs)
                loss.backward()
                ae_optimizer.step()

                ae_loss += loss.item()

            print(f"AE Epoch {epoch + 1}/5 | Loss: {ae_loss / len(train_loader):.4f}")

        print("AutoEncoder training complete!\n")

        # 3️⃣ FREEZE AUTOENCODER ENCODER
        for param in autoencoder.encoder.parameters():
            param.requires_grad = False

        autoencoder.eval()

        # 4️⃣ CREATE RESNET CLASSIFIER
        classifier = models.ResNetClassifier(num_classes=num_classes, encoded_dim=256).to(device)

        model = models.EncoderClassifierWrapper(autoencoder, classifier).to(device)

        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        print("\nTraining Encoder + ResNet Classifier...")
        train(model, train_loader, optimizer, criterion, device, epochs=10)
        _, acc = evaluate(model, test_loader, criterion, device)

        torch.save(model.state_dict(), "model_7_encoder_resnet.pth")
        save_accuracy("model_7_encoder_resnet_acc.txt", acc)

        print("Saved Encoder+ResNet model and accuracy file")

        print("\nVisualizing reconstruction with trained AutoEncoder...")
        models.visualize_reconstruction(autoencoder, test_loader, device, num_images=6)


    else:
        print("⛔ Invalid option! Choose 1–7")


if __name__ == "__main__":
    main()
