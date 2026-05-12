import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


class Actions:
    LEFT = 0
    NOTHING = 1
    RIGHT = 2


class MountainCarFeatureExtractor(FeatureExtractor):

    def __init__(self, env):
        self.env = env

        self.position_min = env.env.observation_space.low[0]
        self.position_max = env.env.observation_space.high[0]

        self.velocity_min = env.env.observation_space.low[1]
        self.velocity_max = env.env.observation_space.high[1]

        self.goal_position = 0.5

        self.features_list = [
            self.f_bias,
            self.f_position,
            self.f_velocity,
            self.f_distance_to_goal,
            self.f_moving_right,
            self.f_action_push_left,
            self.f_action_no_push,
            self.f_action_push_right,
            self.f_good_momentum
        ]

    def get_num_actions(self):
        return 3

    def get_num_features(self):
        return len(self.features_list) * self.get_num_actions()

    def get_action_one_hot_encoded(self, action):
        one_hot = np.zeros(self.get_num_actions())
        one_hot[action] = 1
        return one_hot

    def is_terminal_state(self, state):
        position = state[0]

        return position >= self.goal_position

    def get_features(self, state, action):

        base_features = np.array(
            [f(state, action) for f in self.features_list],
            dtype=float
        )

        action_one_hot = self.get_action_one_hot_encoded(action)

        return np.kron(action_one_hot, base_features)

    def normalize_position(self, position):

        return (
            (position - self.position_min)
            / (self.position_max - self.position_min)
        )

    def normalize_velocity(self, velocity):

        return (
            (velocity - self.velocity_min)
            / (self.velocity_max - self.velocity_min)
        )

    def f_bias(self, state, action):
        return 1.0

    def f_position(self, state, action):

        position = state[0]

        return self.normalize_position(position)

    def f_velocity(self, state, action):

        velocity = state[1]

        return self.normalize_velocity(velocity)

    def f_distance_to_goal(self, state, action):

        position = state[0]

        distance = self.goal_position - position

        return max(0.0, distance)

    def f_moving_right(self, state, action):

        velocity = state[1]

        if velocity > 0:
            return 1.0

        return 0.0

    def f_action_push_left(self, state, action):

        if action == Actions.LEFT:
            return 1.0

        return 0.0

    def f_action_no_push(self, state, action):

        if action == Actions.NOTHING:
            return 1.0

        return 0.0

    def f_action_push_right(self, state, action):

        if action == Actions.RIGHT:
            return 1.0

        return 0.0

    def f_good_momentum(self, state, action):

        position = state[0]
        velocity = state[1]

        if (
            position < -0.5
            and velocity < 0
            and action == Actions.LEFT
        ):
            return 1.0

        if (
            position > -0.5
            and velocity > 0
            and action == Actions.RIGHT
        ):
            return 1.0

        return 0.0