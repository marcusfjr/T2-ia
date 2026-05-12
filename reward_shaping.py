class PotentialRewardShaper:

    def __init__(self, env_name, gamma=0.99):
        self.env_name = env_name
        self.gamma = gamma

    def potential(self, state):
        if self.env_name == "CliffWalking-v1":
            return self.cliff_walking_potential(state)

        if self.env_name == "FrozenLake-v1":
            return self.frozen_lake_potential(state)

        return 0.0

    def shape_reward(self, state, reward, next_state):
        return (
            reward
            + self.gamma * self.potential(next_state)
            - self.potential(state)
        )

    def cliff_walking_potential(self, state):
        rows = 4
        cols = 12
        goal = (3, 11)

        row = state // cols
        col = state % cols

        distance = abs(row - goal[0]) + abs(col - goal[1])

        max_distance = rows + cols

        return -distance / max_distance

    def frozen_lake_potential(self, state):
        rows = 4
        cols = 4
        goal = (3, 3)

        row = state // cols
        col = state % cols

        distance = abs(row - goal[0]) + abs(col - goal[1])

        max_distance = rows + cols

        return -distance / max_distance