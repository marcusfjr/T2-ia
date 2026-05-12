import math
import random


class MCTSNode:

    def __init__(self, game, parent=None, move=None):
        self.game = game
        self.parent = parent
        self.move = move

        self.children = []
        self.untried_moves = game.available_moves()

        self.visits = 0
        self.wins = 0

    def fully_expanded(self):
        return len(self.untried_moves) == 0

    def best_child(self, exploration=1.41):
        best_score = -math.inf
        best_child = None

        for child in self.children:

            exploitation = child.wins / child.visits

            exploration_score = exploration * math.sqrt(
                math.log(self.visits) / child.visits
            )

            score = exploitation + exploration_score

            if score > best_score:
                best_score = score
                best_child = child

        return best_child


class MCTSQuartoAgent:

    def __init__(self, iterations=500):
        self.iterations = iterations

    def choose_move(self, game):
        root = MCTSNode(game.copy())

        for _ in range(self.iterations):

            node = root

            # 1. Selection
            while (
                not node.game.terminal()
                and node.fully_expanded()
            ):
                node = node.best_child()

            # 2. Expansion
            if (
                not node.game.terminal()
                and len(node.untried_moves) > 0
            ):
                move = random.choice(node.untried_moves)
                node.untried_moves.remove(move)

                new_game = node.game.copy()
                new_game.make_move(move)

                child = MCTSNode(
                    new_game,
                    parent=node,
                    move=move
                )

                node.children.append(child)
                node = child

            # 3. Simulation
            result = self.simulate_random_game(
                node.game.copy()
            )

            # 4. Backpropagation
            self.backpropagate(node, result)

        if len(root.children) == 0:
            return None

        best_child = max(
            root.children,
            key=lambda child: child.visits
        )

        return best_child.move

    def simulate_random_game(self, game):
        """
        Simula uma partida aleatória até terminar.
        """

        while not game.terminal():

            moves = game.available_moves()

            if len(moves) == 0:
                return 0

            move = random.choice(moves)
            game.make_move(move)

        if game.winner():
            return 1

        return 0

    def backpropagate(self, node, result):
        """
        Atualiza visitas e vitórias dos nós.
        """

        while node is not None:

            node.visits += 1
            node.wins += result

            # alterna perspectiva entre jogadores
            result = 1 - result

            node = node.parent