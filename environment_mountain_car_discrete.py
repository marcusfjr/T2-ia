import numpy as np

from rl.environment import Environment


class MountainCarDiscreteEnvironment(Environment):

    def __init__(self, env, position_bins=20, velocity_bins=20):
        super().__init__(env)

        self.position_bins = position_bins
        self.velocity_bins = velocity_bins

        self.position_min = env.observation_space.low[0]
        self.position_max = env.observation_space.high[0]

        self.velocity_min = env.observation_space.low[1]
        self.velocity_max = env.observation_space.high[1]

        self.position_edges = np.linspace(
            self.position_min,
            self.position_max,
            self.position_bins + 1
        )[1:-1]

        self.velocity_edges = np.linspace(
            self.velocity_min,
            self.velocity_max,
            self.velocity_bins + 1
        )[1:-1]

    def get_num_states(self):
        return self.position_bins * self.velocity_bins

    def get_num_actions(self):
        return self.env.action_space.n

    def get_state_id(self, state):
        position = state[0]
        velocity = state[1]

        position_bin = np.digitize(
            position,
            self.position_edges
        )

        velocity_bin = np.digitize(
            velocity,
            self.velocity_edges
        )

        state_id = (
            position_bin * self.velocity_bins
            + velocity_bin
        )

        return int(state_id)

    def get_random_action(self):
        return self.env.action_space.sample()