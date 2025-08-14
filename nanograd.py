import math
import random


class Value:
    """
    يمثل عقدة في الرسم البياني الحسابي.
    """

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        
        return out

    def __radd__(self, other): # FIX: Added to handle sum() and cases like 0 + Value
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward

        return out

    def __pow__(self, other):
        assert isinstance(
            other, (int, float)
        ), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad

        out._backward = _backward

        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def exp(self):
        # IMPROVEMENT: Added general exponentiation operation
        x = self.data
        out = Value(math.exp(x), (self,), 'exp')

        def _backward():
            # The derivative of e^x is e^x
            self.grad += out.data * out.grad
        out._backward = _backward

        return out

    def tanh(self):
        # IMPROVEMENT: Re-implemented using the graph operations for better modularity
        x2 = self * 2
        e2x = x2.exp()
        out = (e2x - 1) / (e2x + 1)
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))

    def __call__(self, x):
        # w * x + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# 1. Setup
# Define the neural network architecture
n = MLP(3, [4, 4, 1])

# Training data: 4 examples, each with 3 inputs
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
# The correct answers (ground truth) for each example
ys = [1.0, -1.0, -1.0, 1.0]

# --- Start Training Loop ---
# Let's train for 100 steps
print("Starting training...")
for k in range(100):

    # --- Step 1: Forward Pass ---
    y_predictions = [n(x) for x in xs]

    # --- Step 2: Loss Calculation ---
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, y_predictions))

    # --- Step 3: Backward Pass ---
    # Before calculating new gradients, reset the old ones to zero
    for p in n.parameters():
        p.grad = 0.0
    # This does all the magic: calculates the gradient of the loss
    # with respect to every single weight and bias in the network
    loss.backward()

    # --- Step 4: Update Weights ---
    # Adjust each weight and bias in the opposite direction of its gradient
    learning_rate = 0.05
    for p in n.parameters():
        p.data -= learning_rate * p.grad

    # Print the loss every 10 steps to track progress
    if k % 10 == 0 or k == 99:
        print(f"Step {k}, Loss: {loss.data}")

# See the final predictions after training
print("\nFinal predictions after training:")
for i, x in enumerate(xs):
    print(f"Input: {x}, Prediction: {n(x).data:.4f}, Actual: {ys[i]}")
