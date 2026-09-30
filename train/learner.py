"""Device-resident CNN policy and full-rollout, bootstrapped A2C updates."""

from tinygrad import Context, Device, Tensor, dtypes, nn
from tinygrad.nn.optim import Adam
from tinygrad.nn.state import get_parameters


class ActorCritic:
    def __init__(self, device: str):
        self.device = Device.canonicalize(device)
        with Context(DEV=self.device):
            self.conv1 = nn.Conv2d(1, 16, 8, stride=4)
            self.conv2 = nn.Conv2d(16, 32, 4, stride=2)
            self.conv3 = nn.Conv2d(32, 32, 3)
            self.hidden = nn.Linear(32 * 4 * 4, 128)
            self.policy = nn.Linear(128, 4)
            self.value = nn.Linear(128, 1)
            Tensor.realize(*get_parameters(self))

    def __call__(self, observations: Tensor) -> tuple[Tensor, Tensor]:
        features = self.conv1(observations).relu()
        features = self.conv2(features).relu()
        features = self.conv3(features).relu().flatten(1)
        features = self.hidden(features).relu()
        return self.policy(features), self.value(features).squeeze(-1)


def discounted_returns(rewards: Tensor, bootstrap_value: Tensor, gamma: float) -> Tensor:
    """Return detached (T,B) targets; a fixed horizon is not a terminal state."""
    running = bootstrap_value.detach()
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

    def sample(self, observations: Tensor) -> Tensor:
        # multinomial creates its random tensor on the default device in tinygrad
        # 0.14, so keep that default local to this operation as well as model init.
        with Context(DEV=self.model.device, TRAINING=0):
            logits, _ = self.model(observations.detach())
            return logits.detach().softmax().multinomial().squeeze(-1).cast(dtypes.int32).detach().realize()

    def update(self, observations: Tensor, actions: Tensor, rewards: Tensor,
               bootstrap_observations: Tensor) -> Tensor:
        horizon, batch_size = rewards.shape
        with Context(DEV=self.model.device, TRAINING=0):
            _, bootstrap_value = self.model(bootstrap_observations.detach())
            targets = discounted_returns(rewards, bootstrap_value, self.gamma).reshape(-1)
        with Context(DEV=self.model.device, TRAINING=1):
            self.optimizer.zero_grad()
            logits, values = self.model(observations.detach().reshape(horizon * batch_size, 1, 64, 64))
            log_probabilities = logits.log_softmax()
            selected = log_probabilities.gather(1, actions.detach().reshape(-1, 1)).squeeze(-1)
            advantages = (targets - values).detach()
            policy_loss = -(selected * advantages).mean()
            value_loss = (values - targets).square().mean()
            entropy = -(log_probabilities.exp() * log_probabilities).sum(-1).mean()
            loss = policy_loss + self.value_coefficient * value_loss - self.entropy_coefficient * entropy
            loss.backward()
            # Materialize these before Adam mutates parameters: returned metrics
            # describe this rollout, never a lazy recomputation with new weights.
            metrics = Tensor.stack(loss, policy_loss, value_loss).detach().realize()
            self.optimizer.step()
            self.optimizer.zero_grad()
            return metrics
