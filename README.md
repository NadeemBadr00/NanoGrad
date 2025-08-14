NanoGrad: A Neural Network from Scratch
Welcome to NanoGrad! This is an educational project where we build a small neural network framework from scratch in Python, inspired by Andrej Karpathy's micrograd.
🎯 About The Project
The goal of this project is to demystify the inner workings of neural networks by building every component manually. We start with the core concept of automatic differentiation (autograd) and build up to a fully functional Multi-Layer Perceptron (MLP) that can be trained on data, all within a single file.
📂 How It Works
The entire project is contained in a single file (nanograd.py) and builds a neural network from the ground up through the following steps:
1. Building the Autograd Engine:
   * A Value class is defined to represent each scalar value in our computations.
   * This class automatically builds a computational graph to keep track of all operations.
   * It includes a backward() method that implements the backpropagation algorithm to compute gradients.
2. Building the Neural Network Components:
   * Using the Value class as a foundation, we build higher-level classes: Neuron, Layer, and MLP (Multi-Layer Perceptron).
3. Training the Network:
   * The file includes a complete training loop that feeds data to the network, calculates the loss, and updates the weights using the computed gradients.
🚀 Getting Started
All you need to do is run the main file to see the neural network in action.
# Run this command in your terminal
python nanograd.py

📄 License
This project is licensed under the MIT License.