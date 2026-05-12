import copy


class BoardQuarto:

    def __init__(self):

        # tamanho do tabuleiro
        self.size = 4

        # cria tabuleiro vazio 4x4
        self.board = [
            [None for _ in range(self.size)]
            for _ in range(self.size)
        ]

        # peças disponíveis
        self.available_pieces = set(range(16))

        # peça atual obrigatória
        self.current_piece = None

    def copy(self):

        return copy.deepcopy(self)

    def piece_attributes(self, piece):
        """
        Retorna os 4 atributos binários da peça.
        """

        return (
            (piece >> 0) & 1,
            (piece >> 1) & 1,
            (piece >> 2) & 1,
            (piece >> 3) & 1
        )

    def piece_name(self, piece):
        """
        Retorna descrição textual da peça.
        """

        attrs = self.piece_attributes(piece)

        size = "Grande" if attrs[0] else "Pequeno"

        color = "Escuro" if attrs[1] else "Claro"

        shape = "Quadrado" if attrs[2] else "Redondo"

        fill = "Sólido" if attrs[3] else "Oco"

        return (
            f"{size} | "
            f"{color} | "
            f"{shape} | "
            f"{fill}"
        )

    def select_piece(self, piece):
        """
        Seleciona a peça que o próximo jogador deverá jogar.
        """

        if piece not in self.available_pieces:
            raise ValueError("Peça indisponível.")

        self.current_piece = piece

    def place_piece(self, row, col):
        """
        Coloca a peça atual no tabuleiro.
        """

        if self.current_piece is None:
            raise ValueError("Nenhuma peça selecionada.")

        if self.board[row][col] is not None:
            raise ValueError("Posição ocupada.")

        # coloca peça
        self.board[row][col] = self.current_piece

        # remove das peças disponíveis
        self.available_pieces.remove(
            self.current_piece
        )

        # limpa peça atual
        self.current_piece = None

    def available_positions(self):

        positions = []

        for row in range(self.size):
            for col in range(self.size):

                if self.board[row][col] is None:
                    positions.append((row, col))

        return positions

    def full(self):

        return len(self.available_positions()) == 0

    def check_line(self, pieces):
        """
        Verifica se uma linha possui
        atributo compartilhado.
        """

        # linha incompleta
        if any(piece is None for piece in pieces):
            return False

        attrs = [
            self.piece_attributes(piece)
            for piece in pieces
        ]

        # verifica os 4 atributos
        for attr_index in range(4):

            values = [
                attr[attr_index]
                for attr in attrs
            ]

            # todos iguais?
            if all(v == values[0] for v in values):
                return True

        return False

    def winner(self):
        """
        Verifica vitória.
        """

        lines = []

        # linhas
        for i in range(self.size):
            lines.append(self.board[i])

        # colunas
        for j in range(self.size):

            column = []

            for i in range(self.size):
                column.append(
                    self.board[i][j]
                )

            lines.append(column)

        # diagonal principal
        lines.append([
            self.board[0][0],
            self.board[1][1],
            self.board[2][2],
            self.board[3][3]
        ])

        # diagonal secundária
        lines.append([
            self.board[0][3],
            self.board[1][2],
            self.board[2][1],
            self.board[3][0]
        ])

        # verifica todas as linhas
        for line in lines:

            if self.check_line(line):
                return True

        return False

    def terminal(self):

        return self.winner() or self.full()

    def available_moves(self):
        """
        Retorna todas as jogadas possíveis.

        Jogada:
        (
            (linha, coluna),
            próxima peça
        )
        """

        moves = []

        if self.current_piece is None:
            return moves

        positions = self.available_positions()

        remaining_pieces = (
            self.available_pieces
            - {self.current_piece}
        )

        # última peça
        if len(remaining_pieces) == 0:

            for pos in positions:
                moves.append((pos, None))

            return moves

        for pos in positions:

            for next_piece in remaining_pieces:

                moves.append(
                    (pos, next_piece)
                )

        return moves

    def make_move(self, move):

        position, next_piece = move

        row, col = position

        self.place_piece(row, col)

        if next_piece is not None:
            self.select_piece(next_piece)

    def print_board(self):

        print("\nTABULEIRO:\n")

        for row in self.board:

            line = ""

            for cell in row:

                if cell is None:
                    line += "[    ] "

                else:
                    line += f"[{cell:02d}] "

            print(line)

        print("\nDescrição das peças no tabuleiro:\n")

        for row in self.board:

            for cell in row:

                if cell is not None:

                    print(
                        f"{cell:02d} -> "
                        f"{self.piece_name(cell)}"
                    )

        print("\nPeças disponíveis:")
        print(sorted(self.available_pieces))

        print("\nPeça atual:")

        if self.current_piece is not None:

            print(
                f"{self.current_piece:02d} -> "
                f"{self.piece_name(self.current_piece)}"
            )

        else:
            print(None)