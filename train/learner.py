"""Device-resident CNN-LSTM policy and terminal-episode recurrent A2C."""

from tinygrad import Context, Device, Tensor, TinyJit, dtypes, nn
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters


class ActorCritic:
    def __init__(self, device: str, mixed_precision: bool = False):
        self.device = Device.canonicalize(device)
        self.compute_dtype = dtypes.float16 if mixed_precision else dtypes.float32
        with Context(DEV=self.device, TRACEMETA=0):
            self.conv1 = nn.Conv2d(1, 16, 8, stride=4)
            self.conv2 = nn.Conv2d(16, 32, 4, stride=2)
            self.conv3 = nn.Conv2d(32, 32, 3)
            self.hidden = nn.Linear(32 * 4 * 4, 128)
            self.memory = nn.Linear(128 + 4 + 1 + 256, 4 * 256)
            # Gate order: input, forget, candidate, output. Retain memory initially.
            self.memory.bias.assign(Tensor.cat(
                Tensor.zeros(256, device=self.device), Tensor.ones(256, device=self.device),
                Tensor.zeros(512, device=self.device)))
            self.policy = nn.Linear(256, 4)
            self.value = nn.Linear(256, 1)
            Tensor.realize(*get_parameters(self))

    def initial_state(self, batch_size: int) -> tuple[Tensor, Tensor]:
        """Independent FP32 hidden/cell states; call once per fresh episode."""
        return (Tensor.zeros(batch_size, 256, device=self.device).realize(),
                Tensor.zeros(batch_size, 256, device=self.device).realize())

    def encode(self, observations: Tensor) -> Tensor:
        # FP32 master weights; optional FP16 visual encoder compute.
        def layer(module, x):
            weight, bias = module.weight.cast(self.compute_dtype), module.bias.cast(self.compute_dtype)
            if isinstance(module, nn.Conv2d):
                return x.conv2d(weight, bias, stride=module.stride, padding=module.padding)
            return x.linear(weight.transpose(), bias)

        features = layer(self.conv1, observations.cast(self.compute_dtype)).relu()
        features = layer(self.conv2, features).relu()
        features = layer(self.conv3, features).relu().flatten(1)
        return layer(self.hidden, features).relu().float()

    def recurrent(self, features: Tensor, state: tuple[Tensor, Tensor],
                  previous_actions: Tensor, previous_rewards: Tensor
                  ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """One step; action -1 encodes the all-zero episode-start token."""
        hidden, cell = state
        action_features = (previous_actions.unsqueeze(-1)
                           == Tensor.arange(4).to(self.device)).float()
        inputs = Tensor.cat(features, action_features, previous_rewards.float().unsqueeze(-1), hidden, dim=-1)
        gates = self.memory(inputs).reshape(features.shape[0], 4, 256)
        cell = gates[:, 1].sigmoid() * cell + gates[:, 0].sigmoid() * gates[:, 2].tanh()
        hidden = gates[:, 3].sigmoid() * cell.tanh()
        return self.policy(hidden), self.value(hidden).squeeze(-1), (hidden, cell)

    def __call__(self, observations: Tensor, state: tuple[Tensor, Tensor],
                 previous_actions: Tensor, previous_rewards: Tensor
                 ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        return self.recurrent(self.encode(observations), state, previous_actions, previous_rewards)


def discounted_returns(rewards: Tensor, gamma: float) -> Tensor:
    """Detached (T,B) targets with zero continuation at the episode boundary."""
    running = Tensor.zeros(rewards.shape[1], device=rewards.device, dtype=dtypes.float32)
    returns = []
    rewards = rewards.detach()
    for step in range(rewards.shape[0] - 1, -1, -1):
        running = rewards[step] + gamma * running
        returns.append(running)
    return Tensor.stack(*returns[::-1]).detach().realize()


class Learner:
    def __init__(self, model: ActorCritic, learning_rate: float = 3e-4, gamma: float = 0.99,
                 entropy_coefficient: float = 0.01, value_coefficient: float = 0.5):
        self.model = model
        self.gamma = gamma
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.optimizer = Adam(get_parameters(model), lr=learning_rate, device=model.device)

        self._gradient_sums = [Tensor.zeros_like(parameter).realize() for parameter in self.optimizer.params]
        self._apply = TinyJit(self._apply_gradients)

    def sample(self, observations: Tensor, state: tuple[Tensor, Tensor],
               previous_actions: Tensor, previous_rewards: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        # multinomial creates its random tensor on the default device in tinygrad
        # 0.14, so keep that default local to this operation as well as model init.
        with Context(DEV=self.model.device, TRAINING=0, TRACEMETA=0):
            logits, _, next_state = self.model(observations.detach(), state, previous_actions, previous_rewards)
            action = logits.detach().softmax().multinomial().squeeze(-1).cast(dtypes.int32).detach()
            hidden, cell = (tensor.detach() for tensor in next_state)
            Tensor.realize(action, hidden, cell)
            return action, (hidden, cell)

    def update(self, observations: Tensor, actions: Tensor, rewards: Tensor) -> Tensor:
        """Accumulate chunk gradients with fixed weights, then update once per episode."""
        episode_length, batch_size = rewards.shape
        # tinygrad 0.14 appends backward trace metadata to reused graph nodes.
        # Production learning needs no diagnostic traces; disable them locally
        # so repeated eager unrolls do not accumulate metadata and slow down.
        with Context(DEV=self.model.device, TRAINING=1, TRACEMETA=0):
            targets = discounted_returns(rewards, self.gamma)
            state = self.model.initial_state(batch_size)
            previous_actions = Tensor.cat(
                Tensor.full((1, batch_size), -1, device=self.model.device, dtype=dtypes.int32),
                actions[:-1].detach(), dim=0).realize()
            previous_rewards = Tensor.cat(
                Tensor.zeros(1, batch_size, device=self.model.device), rewards[:-1].detach(), dim=0).realize()
            metrics = Tensor.zeros(3, device=self.model.device).realize()
            Tensor.realize(*(total.assign(Tensor.zeros_like(total)) for total in self._gradient_sums))
            for start in range(0, episode_length, 64):
                end = min(start + 64, episode_length)
                # Keep backward execution outside TinyJit: 64-step recurrent
                # backward captures failed to finish in Metal smoke runs.
                inputs = [tensor[start:end].detach() for tensor in
                          (observations, actions, targets, previous_actions, previous_rewards)]
                chunk_metrics, next_state, gradients = self._chunk_gradients(*inputs, state)
                weight = (end - start) / episode_length
                Tensor.realize(metrics.assign(metrics + chunk_metrics * weight),
                               *(total.assign(total + gradient * weight)
                                 for total, gradient in zip(self._gradient_sums, gradients)),
                               *(current.assign(next_tensor) for current, next_tensor in zip(state, next_state)))
            self._apply()
            return metrics

    def _chunk_gradients(self, observations: Tensor, actions: Tensor, targets: Tensor,
                         previous_actions: Tensor, previous_rewards: Tensor, state: tuple[Tensor, Tensor]):
        """Time-ordered unroll with detached boundary state and device-resident gradients."""
        length, batch_size = actions.shape
        with Context(DEV=self.model.device, TRAINING=1):
            self.optimizer.zero_grad()
            features = self.model.encode(observations.reshape(
                length * batch_size, 1, 64, 64)).reshape(length, batch_size, 128)
            chunk_logits, chunk_values = [], []
            for step in range(length):
                logits, values, state = self.model.recurrent(
                    features[step], state, previous_actions[step], previous_rewards[step])
                chunk_logits.append(logits)
                chunk_values.append(values)
            logits, values = Tensor.stack(*chunk_logits), Tensor.stack(*chunk_values)
            log_probabilities = logits.log_softmax()
            selected = log_probabilities.gather(2, actions.unsqueeze(-1)).squeeze(-1)
            advantages = (targets - values).detach()
            policy_loss = -(selected * advantages).mean()
            value_loss = (values - targets).square().mean()
            entropy = -(log_probabilities.exp() * log_probabilities).sum(-1).mean()
            loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
            scale = 128.0 if self.model.compute_dtype == dtypes.float16 else 1.0
            (loss * scale).backward()
            metrics = Tensor.stack(loss, policy_loss, value_loss).detach()
            state = tuple(tensor.detach() for tensor in state)
            gradients = tuple(parameter.grad.detach() for parameter in self.optimizer.params)
            Tensor.realize(metrics, *state, *gradients)
            self.optimizer.zero_grad()
            return metrics, state, gradients

    def _apply_gradients(self):
        with Context(DEV=self.model.device, TRAINING=1):
            scale = 128.0 if self.model.compute_dtype == dtypes.float16 else 1.0
            for parameter, total in zip(self.optimizer.params, self._gradient_sums):
                parameter.grad = total / scale
            self.optimizer.step()
            self.optimizer.zero_grad()
