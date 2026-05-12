import pickle
import random

import numpy as np


class SARSAAgentTabular:

    def __init__(
        self,
        env,
        learning_rate=0.1,
        gamma=0.99,
        epsilon=1.0,
        min_epsilon=0.01,
        epsilon_decay_rate=0.0005
    ):
        self.env = env
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.min_epsilon = min_epsilon
        self.epsilon_decay_rate = epsilon_decay_rate

        self.q_table = np.zeros(
            (
                self.env.get_num_states(),
                self.env.get_num_actions()
            )
        )

    def choose_action(self, state_id, is_in_exploration_mode=True):
        if (
            is_in_exploration_mode
            and random.random() < self.epsilon
        ):
            return self.env.get_random_action()

        return int(np.argmax(self.q_table[state_id]))

    def update(
        self,
        state_id,
        action,
        reward,
        next_state_id,
        next_action,
        terminated
    ):
        current_q = self.q_table[state_id][action]

        if terminated:
            target = reward

        else:
            target = (
                reward
                + self.gamma
                * self.q_table[next_state_id][next_action]
            )

        td_error = target - current_q

        self.q_table[state_id][action] += (
            self.learning_rate * td_error
        )

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon - self.epsilon_decay_rate
        )

    def policy(self, state):
        state_id = self.env.get_state_id(state)

        return self.choose_action(
            state_id,
            is_in_exploration_mode=False
        )

    def save_agent(self, filename):
        with open(filename, "wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load_agent(filename):
        with open(filename, "rb") as file:
            return pickle.load(file)