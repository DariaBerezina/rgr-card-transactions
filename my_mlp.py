import numpy as np


class MyMLP:
    def __init__(self, layer_sizes, activations, learning_rate=0.01,
                 optimizer='sgd', random_state=42):
        if len(layer_sizes) < 2 or len(activations) != len(layer_sizes) - 1:
            raise ValueError('Укажите размеры слоёв и активации.')
        if any(size < 1 for size in layer_sizes):
            raise ValueError('Размер слоя должен быть положительным.')
        if any(name not in ('sigmoid', 'tanh', 'relu', 'linear', 'softmax') for name in activations):
            raise ValueError('Неизвестная активация.')
        if optimizer not in ('sgd', 'rmsprop', 'adam') or learning_rate <= 0:
            raise ValueError('Некорректные параметры оптимизатора.')
        self.activations = list(activations)
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.rng = np.random.default_rng(random_state)
        self.weights = []
        self.biases = []
        for n_in, n_out, activation in zip(layer_sizes[:-1], layer_sizes[1:], activations):
            scale = np.sqrt(2 / n_in) if activation == 'relu' else np.sqrt(2 / (n_in + n_out))
            self.weights.append(self.rng.normal(0, scale, (n_in, n_out)))
            self.biases.append(np.zeros((1, n_out)))
        self.m_w = [np.zeros_like(w) for w in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_w = [np.zeros_like(w) for w in self.weights]
        self.v_b = [np.zeros_like(b) for b in self.biases]
        self.step = 0
        self.history = {'loss': [], 'val_loss': []}

    @staticmethod
    def activate(z, name):
        if name == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        if name == 'tanh':
            return np.tanh(z)
        if name == 'relu':
            return np.maximum(0, z)
        if name == 'softmax':
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / exp_z.sum(axis=1, keepdims=True)
        return z

    @staticmethod
    def activation_backward(grad, z, a, name):
        if name == 'sigmoid':
            return grad * a * (1 - a)
        if name == 'tanh':
            return grad * (1 - a ** 2)
        if name == 'relu':
            return grad * (z > 0)
        if name == 'softmax':
            return a * (grad - np.sum(grad * a, axis=1, keepdims=True))
        return grad

    def forward(self, X):
        self.a_values = [np.asarray(X, dtype=float)]
        self.z_values = []
        for W, b, name in zip(self.weights, self.biases, self.activations):
            z = self.a_values[-1] @ W + b
            a = self.activate(z, name)
            self.z_values.append(z)
            self.a_values.append(a)
        return self.a_values[-1]

    def backward(self, grad_output, fused_output=False):
        grad_w = [None] * len(self.weights)
        grad_b = [None] * len(self.biases)
        grad = grad_output
        for i in reversed(range(len(self.weights))):
            if i == len(self.weights) - 1 and fused_output:
                delta = grad
            else:
                delta = self.activation_backward(
                    grad, self.z_values[i], self.a_values[i + 1], self.activations[i]
                )
            grad_w[i] = self.a_values[i].T @ delta
            grad_b[i] = np.sum(delta, axis=0, keepdims=True)
            grad = delta @ self.weights[i].T
        return grad_w, grad_b, grad

    def loss_and_gradient(self, y, prediction, loss):
        y = np.asarray(y, dtype=float).reshape(prediction.shape)
        if loss == 'mse':
            error = prediction - y
            return np.mean(error ** 2), 2 * error / error.size, False
        if loss == 'binary_crossentropy':
            if self.activations[-1] != 'sigmoid':
                raise ValueError('Для BCE требуется sigmoid.')
            z = self.z_values[-1]
            value = np.mean(np.logaddexp(0, z) - y * z)
            return value, (prediction - y) / y.size, True
        if loss == 'categorical_crossentropy':
            if self.activations[-1] != 'softmax':
                raise ValueError('Для CCE требуется softmax.')
            z = self.z_values[-1]
            max_z = np.max(z, axis=1, keepdims=True)
            log_sum_exp = max_z + np.log(np.exp(z - max_z).sum(axis=1, keepdims=True))
            value = -np.mean(np.sum(y * (z - log_sum_exp), axis=1))
            return value, (prediction - y) / len(y), True
        raise ValueError('Неизвестная функция потерь.')

    def _update_parameter(self, param, grad, first, second):
        if self.optimizer == 'sgd':
            param -= self.learning_rate * grad
        elif self.optimizer == 'rmsprop':
            second *= 0.9
            second += 0.1 * grad ** 2
            param -= self.learning_rate * grad / (np.sqrt(second) + 1e-8)
        else:
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad ** 2
            m_hat = first / (1 - 0.9 ** self.step)
            v_hat = second / (1 - 0.999 ** self.step)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

    def update(self, grad_w, grad_b):
        self.step += 1
        for i in range(len(self.weights)):
            self._update_parameter(self.weights[i], grad_w[i], self.m_w[i], self.v_w[i])
            self._update_parameter(self.biases[i], grad_b[i], self.m_b[i], self.v_b[i])

    def fit(self, X, y, epochs=30, batch_size=None, loss='mse',
            validation_data=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(len(X), -1)
        if batch_size is None:
            batch_size = len(X)
        if batch_size < 1 or epochs < 1:
            raise ValueError('Некорректный размер батча или число эпох.')
        self.history = {'loss': [], 'val_loss': []}
        for epoch in range(epochs):
            indices = self.rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                batch = indices[start:start + batch_size]
                prediction = self.forward(X[batch])
                _, grad, fused = self.loss_and_gradient(y[batch], prediction, loss)
                grad_w, grad_b, _ = self.backward(grad, fused_output=fused)
                self.update(grad_w, grad_b)
            prediction = self.forward(X)
            train_loss, _, _ = self.loss_and_gradient(y, prediction, loss)
            self.history['loss'].append(train_loss)
            if validation_data is not None:
                X_val, y_val = validation_data
                val_prediction = self.forward(X_val)
                val_loss, _, _ = self.loss_and_gradient(y_val, val_prediction, loss)
                self.history['val_loss'].append(val_loss)
        return self.history

    def predict(self, X):
        output = np.asarray(X, dtype=float)
        for weights, bias, name in zip(self.weights, self.biases, self.activations):
            output = self.activate(output @ weights + bias, name)
        return output
