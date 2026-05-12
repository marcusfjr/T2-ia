import math


class MinimaxQuartoAgent:

    def __init__(self, depth=2):
        self.depth = depth
        self.win_score = 100000

    def choose_move(self, game):
        """
        Escolhe a melhor jogada possível usando Minimax
        com profundidade limitada.
        """

        best_move = None
        best_score = -math.inf

        alpha = -math.inf
        beta = math.inf

        for move in game.available_moves():

            new_game = game.copy()
            new_game.make_move(move)

            score = -self.negamax(
                new_game,
                self.depth - 1,
                -beta,
                -alpha
            )

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, score)

        return best_move

    def negamax(self, game, depth, alpha, beta):
        """
        Versão simplificada do Minimax.

        Como o jogo é de dois jogadores e soma zero,
        a vantagem de um jogador é a desvantagem do outro.
        """

        if game.winner():
            return -self.win_score

        if game.full():
            return 0

        if depth == 0:
            return self.evaluate(game)

        best_score = -math.inf

        for move in game.available_moves():

            new_game = game.copy()
            new_game.make_move(move)

            score = -self.negamax(
                new_game,
                depth - 1,
                -beta,
                -alpha
            )

            best_score = max(best_score, score)

            alpha = max(alpha, score)

            if alpha >= beta:
                break

        return best_score

    def evaluate(self, game):
        """
        Função heurística.

        Ela estima se o estado atual é bom ou ruim
        quando a profundidade máxima foi atingida.
        """

        score = 0

        # vantagem se a peça atual permite vitória imediata
        score += 5000 * self.count_immediate_wins(game)

        # avalia linhas, colunas e diagonais promissoras
        for line in self.get_all_lines(game):
            score += self.evaluate_line(game, line)

        return score

    def count_immediate_wins(self, game):
        """
        Conta quantas posições permitem vencer imediatamente
        com a peça atual.
        """

        if game.current_piece is None:
            return 0

        count = 0

        for row, col in game.available_positions():

            new_game = game.copy()

            remaining = (
                new_game.available_pieces
                - {new_game.current_piece}
            )

            if len(remaining) > 0:
                next_piece = next(iter(remaining))
            else:
                next_piece = None

            new_game.make_move(
                ((row, col), next_piece)
            )

            if new_game.winner():
                count += 1

        return count

    def get_all_lines(self, game):
        """
        Retorna todas as linhas possíveis de vitória:
        4 linhas, 4 colunas e 2 diagonais.
        """

        lines = []

        # linhas
        for row in range(game.size):
            lines.append(game.board[row])

        # colunas
        for col in range(game.size):

            column = []

            for row in range(game.size):
                column.append(
                    game.board[row][col]
                )

            lines.append(column)

        # diagonal principal
        lines.append([
            game.board[0][0],
            game.board[1][1],
            game.board[2][2],
            game.board[3][3]
        ])

        # diagonal secundária
        lines.append([
            game.board[0][3],
            game.board[1][2],
            game.board[2][1],
            game.board[3][0]
        ])

        return lines

    def evaluate_line(self, game, line):
        """
        Avalia uma linha parcial.

        Quanto mais peças em uma linha compartilham
        um atributo, mais promissora ela é.
        """

        pieces = [
            piece for piece in line
            if piece is not None
        ]

        if len(pieces) == 0:
            return 0

        attrs = [
            game.piece_attributes(piece)
            for piece in pieces
        ]

        shared_attributes = 0

        for attr_index in range(4):

            values = [
                attr[attr_index]
                for attr in attrs
            ]

            if all(value == values[0] for value in values):
                shared_attributes += 1

        if shared_attributes == 0:
            return 0

        if len(pieces) == 3:
            return 200 * shared_attributes

        if len(pieces) == 2:
            return 30 * shared_attributes

        if len(pieces) == 1:
            return 5 * shared_attributes

        return 0