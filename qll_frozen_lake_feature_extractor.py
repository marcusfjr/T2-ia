import numpy as np
from rl.qll_feature_extractor import FeatureExtractor


class Actions:
    LEFT = 0
    DOWN = 1
    RIGHT = 2
    UP = 3


class FrozenLakeFeatureExtractor(FeatureExtractor):

    def __init__(self, env):
        self.env = env
        self.rows = 4
        self.cols = 4
        self.goal = (3, 3)

        self.holes = {
            (1, 1),
            (1, 3),
            (2, 3),
            (3, 0)
        }

        self.features_list = [
            self.f_bias,
            self.f_row,
            self.f_col,
            self.f_distance_to_goal,
            self.f_near_hole,
            self.f_moves_toward_goal,
            self.f_moves_into_hole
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
        row, col = self.state_to_position(state)

        return (
            (row, col) == self.goal
            or (row, col) in self.holes
        )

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

        if action == Actions.LEFT:
            col -= 1
        elif action == Actions.DOWN:
            row += 1
        elif action == Actions.RIGHT:
            col += 1
        elif action == Actions.UP:
            row -= 1

        row = min(max(row, 0), self.rows - 1)
        col = min(max(col, 0), self.cols - 1)

        return row, col

    def manhattan_distance(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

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

        distance = self.manhattan_distance(
            position,
            self.goal
        )

        return 1.0 / (distance + 1.0)

    def f_near_hole(self, state, action):
        row, col = self.state_to_position(state)

        neighbors = [
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1)
        ]

        for neighbor in neighbors:
            if neighbor in self.holes:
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

    def f_moves_into_hole(self, state, action):
        next_position = self.next_position(state, action)

        if next_position in self.holes:
            return 1.0

        return 0.0