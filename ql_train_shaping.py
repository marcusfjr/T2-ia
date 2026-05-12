import argparse
import pickle
import sys
from pathlib import Path
from typing import Callable, Dict

if __package__ is None or __package__ == "":
    package_root = Path(__file__).resolve().parents[1]

    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

import gymnasium as gym

from rl.environment_blackjack import BlackjackEnvironment
from rl.environment_cliff_walking import CliffWalkingEnvironment
from rl.environment_frozen_lake import FrozenLakeEnvironment
from rl.environment_taxi import TaxiEnvironment

from rl.qlt import QLearningAgentTabular
from rl.reward_shaping import PotentialRewardShaper


EnvironmentWrapper = Callable[[gym.Env], object]


ENVIRONMENT_WRAPPERS: Dict[str, EnvironmentWrapper] = {
    "Taxi-v3": TaxiEnvironment,
    "Blackjack-v1": BlackjackEnvironment,
    "CliffWalking-v1": CliffWalkingEnvironment,
    "FrozenLake-v1": FrozenLakeEnvironment
}


def main():

    parser = argparse.ArgumentParser(
        description="Train Q-learning with reward shaping"
    )

    parser.add_argument(
        "--env_name",
        type=str,
        default="CliffWalking-v1"
    )

    parser.add_argument(
        "--num_episodes",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99
    )

    parser.add_argument(
        "--epsilon",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--min_epsilon",
        type=float,
        default=0.01
    )

    parser.add_argument(
        "--epsilon_decay_rate",
        type=float,
        default=0.0005
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=500
    )

    args = parser.parse_args()

    if args.env_name not in ENVIRONMENT_WRAPPERS:

        raise ValueError(
            f"Unsupported environment: {args.env_name}. "
            f"Choose from {list(ENVIRONMENT_WRAPPERS.keys())}"
        )

    base_env = gym.make(args.env_name)

    if hasattr(base_env, "env"):
        base_env = base_env.env

    wrapper_cls = ENVIRONMENT_WRAPPERS[args.env_name]

    env = wrapper_cls(base_env)

    shaper = PotentialRewardShaper(
        env_name=args.env_name,
        gamma=args.gamma
    )

    agent = QLearningAgentTabular(
        env=env,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        epsilon_decay_rate=args.epsilon_decay_rate
    )

    # atributos customizados
    agent.epsilon = args.epsilon

    agent.custom_min_epsilon = args.min_epsilon

    agent.custom_epsilon_decay_rate = (
        args.epsilon_decay_rate
    )

    rewards = []

    for episode in range(args.num_episodes):

        state, _ = env.reset()

        state_id = env.get_state_id(state)

        terminated = False
        truncated = False

        total_reward = 0

        steps = 0

        while (
            not terminated
            and not truncated
            and steps < args.max_steps
        ):

            action = agent.choose_action(
                state_id,
                is_in_exploration_mode=True
            )

            next_state, reward, terminated, truncated, _ = env.step(action)

            next_state_id = env.get_state_id(next_state)

            shaped_reward = shaper.shape_reward(
                state_id,
                reward,
                next_state_id
            )

            agent.update(
                state_id,
                action,
                shaped_reward,
                next_state_id
            )

            state_id = next_state_id

            total_reward += reward

            steps += 1

        # epsilon decay manual
        agent.epsilon = max(
            agent.custom_min_epsilon,
            agent.epsilon
            - agent.custom_epsilon_decay_rate
        )

        rewards.append(total_reward)

        if (episode + 1) % 1000 == 0:

            recent_average = (
                sum(rewards[-1000:]) / 1000
            )

            print(
                f"Episode {episode + 1}/{args.num_episodes} "
                f"- avg reward: {recent_average:.2f} "
                f"- epsilon: {agent.epsilon:.3f}"
            )

    model_path = (
        f"{args.env_name.lower()}-tabular-shaping-agent.pkl"
    )

    with open(model_path, "wb") as file:
        pickle.dump(agent, file)

    print(
        f"\nSaved shaped Q-learning agent to "
        f"{model_path}"
    )

    base_env.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())