"""Device-resident CNN policy and terminal-episode A2C updates."""

from tinygrad import Context, Device, Tensor, TinyJit, dtypes, nn
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters


class ActorCritic:
    def __init__(self, device: str, mixed_precision: bool = False):
        self.device = Device.canonicalize(device)
        self.compute_dtype = dtypes.float16 if mixed_precision else dtypes.float32
        with Context(DEV=self.device):
            self.conv1 = nn.Conv2d(1, 16, 8, stride=4)
            self.conv2 = nn.Conv2d(16, 32, 4, stride=2)
            self.conv3 = nn.Conv2d(32, 32, 3)
            self.hidden = nn.Linear(32 * 4 * 4, 128)
            self.policy = nn.Linear(128, 4)
            self.value = nn.Linear(128, 1)
            Tensor.realize(*get_parameters(self))

    def __call__(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        # FP32 master weights/Adam state; FP16 convolutions and matrix multiplies.
        def layer(module, x):
            weight, bias = module.weight.cast(self.compute_dtype), module.bias.cast(self.compute_dtype)
            if isinstance(module, nn.Conv2d):
                return x.conv2d(weight, bias, stride=module.stride, padding=module.padding)
            return x.linear(weight.transpose(), bias)

        features = layer(self.conv1, observations.cast(self.compute_dtype)).relu()
        features = layer(self.conv2, features).relu()
        features = layer(self.conv3, features).relu().flatten(1)
        features = layer(self.hidden, features).relu()
        return layer(self.policy, features).float(), layer(self.value, features).float().squeeze(-1)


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

        self._update = TinyJit(self._update_episode)
    def sample(self, observations: Tensor) -> Tensor:
        # multinomial creates its random tensor on the default device in tinygrad
        # 0.14, so keep that default local to this operation as well as model init.
        with Context(DEV=self.model.device, TRAINING=0):
            logits, _ = self.model(observations.detach())
            return logits.detach().softmax().multinomial().squeeze(-1).cast(dtypes.int32).detach().realize()

    def update(self, observations: Tensor, actions: Tensor, rewards: Tensor) -> Tensor:
        # Clone metrics because JIT replay reuses output storage.
        return self._update(observations, actions, rewards).clone().realize()

    def _update_episode(self, observations: Tensor, actions: Tensor, rewards: Tensor) -> Tensor:
        episode_length, batch_size = rewards.shape
        targets = discounted_returns(rewards, self.gamma).reshape(-1)
        with Context(DEV=self.model.device, TRAINING=1):
            self.optimizer.zero_grad()
            logits, values = self.model(observations.detach().reshape(episode_length * batch_size, 1, 64, 64))
            log_probabilities = logits.log_softmax()
            selected = log_probabilities.gather(1, actions.detach().reshape(-1, 1)).squeeze(-1)
            advantages = (targets - values).detach()
            policy_loss = -(selected * advantages).mean()
            value_loss = (values - targets).square().mean()
            entropy = -(log_probabilities.exp() * log_probabilities).sum(-1).mean()
            loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
            # Fixed loss scaling keeps small activation gradients representable.
            scale = 128.0 if self.model.compute_dtype == dtypes.float16 else 1.0
            (loss * scale).backward()
            for parameter in self.optimizer.params:
                parameter.grad = parameter.grad / scale
            # Materialize these before Adam mutates parameters: returned metrics
            # describe this rollout, never a lazy recomputation with new weights.
            metrics = Tensor.stack(loss, policy_loss, value_loss).detach().realize()
            self.optimizer.step()
            self.optimizer.zero_grad()
            return metrics
