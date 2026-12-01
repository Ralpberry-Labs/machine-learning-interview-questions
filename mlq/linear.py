"""Linear and logistic regression trained with batch gradient descent."""
import math


def _dot(w, x):
    return sum(wi * xi for wi, xi in zip(w, x))


def sigmoid(z):
    # Numerically stable: never calls exp on a large positive number.
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


class LinearRegression:
    """Minimizes mean squared error. l2 > 0 gives ridge regression."""

    def __init__(self, lr=0.05, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w, self.b = [], 0.0

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(self.epochs):
            grad_w, grad_b = [0.0] * d, 0.0
            for xi, yi in zip(X, y):
                err = _dot(self.w, xi) + self.b - yi  # derivative of 0.5 * err^2
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                self.w[j] -= self.lr * (grad_w[j] / n + self.l2 * self.w[j])  # bias not regularized
            self.b -= self.lr * grad_b / n
        return self

    def predict(self, X):
        return [_dot(self.w, x) + self.b for x in X]


class LogisticRegression:
    """Binary classifier minimizing log loss. The gradient has the same form as linear regression."""

    def __init__(self, lr=0.1, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.w, self.b = [], 0.0

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(self.epochs):
            grad_w, grad_b = [0.0] * d, 0.0
            for xi, yi in zip(X, y):
                err = sigmoid(_dot(self.w, xi) + self.b) - yi  # dL/dz for sigmoid + log loss
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                self.w[j] -= self.lr * (grad_w[j] / n + self.l2 * self.w[j])
            self.b -= self.lr * grad_b / n
        return self

    def predict_proba(self, X):
        return [sigmoid(_dot(self.w, x) + self.b) for x in X]

    def predict(self, X, threshold=0.5):
        return [int(p >= threshold) for p in self.predict_proba(X)]
