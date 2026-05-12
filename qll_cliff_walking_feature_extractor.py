import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


class Actions:
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class CliffWalkingFeatureExtractor(FeatureExtractor):

    def __init__(self, env):
        self.env = env
        self.rows = 4
        self.cols = 12
        self.goal = (3, 11)

        self.features_list = [
            self.f_bias,
            self.f_row,
            self.f_col,
            self.f_distance_to_goal,
            self.f_near_cliff,
            self.f_moves_toward_goal,
            self.f_moves_into_cliff
        ]

    def get_num_actions(self):
        return 4

    def get_num_features(self):
        return len(self.features_list) * self.get_num_actions()

    def get_action_one_hot_encoded(self, action):
        one_hot = np.zeros(self.get_num_actions())
        one_hot[action] = 1
        return one_hot

    def is_terminal_state(self, state):
        return state == 47

    def get_features(self, state, action):
        base_features = np.array(
            [f(state, action) for f in self.features_list],
            dtype=float
        )

        action_one_hot = self.get_action_one_hot_encoded(action)

        return np.kron(action_one_hot, base_features)

    def state_to_position(self, state):
        row = state // self.cols
        col = state % self.cols

        return row, col

    def next_position(self, state, action):
        row, col = self.state_to_position(state)

        if action == Actions.UP:
            row -= 1
        elif action == Actions.RIGHT:
            col += 1
        elif action == Actions.DOWN:
            row += 1
        elif action == Actions.LEFT:
            col -= 1

        row = min(max(row, 0), self.rows - 1)
        col = min(max(col, 0), self.cols - 1)

        return row, col

    def manhattan_distance(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def is_cliff_position(self, row, col):
        return row == 3 and 1 <= col <= 10

    def f_bias(self, state, action):
        return 1.0

    def f_row(self, state, action):
        row, _ = self.state_to_position(state)
        return row / (self.rows - 1)

    def f_col(self, state, action):
        _, col = self.state_to_position(state)
        return col / (self.cols - 1)

    def f_distance_to_goal(self, state, action):
        position = self.state_to_position(state)
        distance = self.manhattan_distance(position, self.goal)

        return 1.0 / (distance + 1.0)

    def f_near_cliff(self, state, action):
        row, col = self.state_to_position(state)

        if row == 2 and 1 <= col <= 10:
            return 1.0

        return 0.0

    def f_moves_toward_goal(self, state, action):
        current_position = self.state_to_position(state)
        next_position = self.next_position(state, action)

        current_distance = self.manhattan_distance(
            current_position,
            self.goal
        )

        next_distance = self.manhattan_distance(
            next_position,
            self.goal
        )

        if next_distance < current_distance:
            return 1.0

        return 0.0

    def f_moves_into_cliff(self, state, action):
        row, col = self.next_position(state, action)

        if self.is_cliff_position(row, col):
            return 1.0

        return 0.0