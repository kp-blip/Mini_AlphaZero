import numpy as np


def softmax(values):
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


class AdamParam:
    def __init__(self, value):
        self.value = value
        self.first_moment = np.zeros_like(value)
        self.second_moment = np.zeros_like(value)

    def update(self, gradient, learning_rate, beta1, beta2, epsilon, step):
        self.first_moment = (
            beta1 * self.first_moment
            + (1 - beta1) * gradient
        )
        self.second_moment = (
            beta2 * self.second_moment
            + (1 - beta2) * (gradient ** 2)
        )
        first_moment_hat = self.first_moment / (1 - beta1 ** step)
        second_moment_hat = self.second_moment / (1 - beta2 ** step)
        self.value -= (
            learning_rate
            * first_moment_hat
            / (np.sqrt(second_moment_hat) + epsilon)
        )


class PolicyValueNet:
    def __init__(self, board_size, action_size, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.board_size = board_size
        self.action_size = action_size
        self.hidden = hidden

        def initialize(fan_in, fan_out):
            scale = np.sqrt(2.0 / fan_in)
            return rng.normal(0, scale, size=(fan_in, fan_out))

        self.W1 = AdamParam(initialize(board_size, hidden))
        self.b1 = AdamParam(np.zeros(hidden))
        self.W2 = AdamParam(initialize(hidden, hidden))
        self.b2 = AdamParam(np.zeros(hidden))
        self.Wp = AdamParam(initialize(hidden, action_size))
        self.bp = AdamParam(np.zeros(action_size))
        self.Wv = AdamParam(initialize(hidden, 1))
        self.bv = AdamParam(np.zeros(1))

        self._params = [
            self.W1,
            self.b1,
            self.W2,
            self.b2,
            self.Wp,
            self.bp,
            self.Wv,
            self.bv,
        ]
        self._step = 0

    def forward(self, inputs):
        z1 = inputs @ self.W1.value + self.b1.value
        a1 = np.maximum(z1, 0)
        z2 = a1 @ self.W2.value + self.b2.value
        a2 = np.maximum(z2, 0)

        policy_logits = a2 @ self.Wp.value + self.bp.value
        policy = softmax(policy_logits)

        value_logits = a2 @ self.Wv.value + self.bv.value
        value = np.tanh(value_logits)

        cache = (
            inputs,
            z1,
            a1,
            z2,
            a2,
            value_logits,
            value,
        )
        return policy, value, cache

    def predict(self, board):
        inputs = board.astype(np.float64).reshape(1, -1)
        policy, value, _ = self.forward(inputs)
        return policy[0], float(value[0, 0])

    def train_step(
        self,
        boards,
        policy_targets,
        value_targets,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
    ):
        inputs = np.asarray(boards, dtype=np.float64)
        policy_targets = np.asarray(policy_targets, dtype=np.float64)
        value_targets = np.asarray(value_targets, dtype=np.float64).reshape(-1, 1)
        batch_size = inputs.shape[0]

        policy, value, cache = self.forward(inputs)
        inputs, z1, a1, z2, a2, _, value = cache

        policy_loss = -np.sum(
            policy_targets * np.log(policy + 1e-12)
        ) / batch_size
        value_loss = np.mean((value_targets - value) ** 2)

        policy_gradient = (policy - policy_targets) / batch_size
        value_gradient = (
            2.0
            * (value - value_targets)
            * (1 - value ** 2)
            / batch_size
        )

        dWp = a2.T @ policy_gradient
        dbp = policy_gradient.sum(axis=0)
        dWv = a2.T @ value_gradient
        dbv = value_gradient.sum(axis=0)

        da2 = (
            policy_gradient @ self.Wp.value.T
            + value_gradient @ self.Wv.value.T
        )
        dz2 = da2 * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)

        da1 = dz2 @ self.W2.value.T
        dz1 = da1 * (z1 > 0)
        dW1 = inputs.T @ dz1
        db1 = dz1.sum(axis=0)

        self._step += 1
        gradients = [dW1, db1, dW2, db2, dWp, dbp, dWv, dbv]
        for parameter, gradient in zip(self._params, gradients):
            parameter.update(
                gradient,
                lr,
                beta1,
                beta2,
                eps,
                self._step,
            )

        return float(policy_loss), float(value_loss)

    def save(self, path):
        values = {
            f"p{index}": parameter.value
            for index, parameter in enumerate(self._params)
        }
        np.savez(path, **values)

    def load(self, path):
        data = np.load(path)
        for index, parameter in enumerate(self._params):
            parameter.value = data[f"p{index}"]
