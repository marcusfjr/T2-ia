from board_quarto import BoardQuarto
from minimax_quarto import MinimaxQuartoAgent
from mcts_quarto import MCTSQuartoAgent
import random


def show_header():
    print("\n======================")
    print("======= QUARTO =======")
    print("======================")


def switch_player(player):
    if player == 1:
        return 2

    return 1


def choose_first_piece(game):
    piece = random.choice(
        list(game.available_pieces)
    )

    game.select_piece(piece)


def ask_game_mode():
    print("\nEscolha o modo de jogo:")
    print("1 - Humano vs Humano")
    print("2 - Humano vs Minimax")
    print("3 - Humano vs MCTS")

    mode = input("Modo: ")

    return mode


def show_available_pieces_with_names(game):
    print("\nPeças disponíveis:\n")

    for piece in sorted(game.available_pieces):
        print(
            f"{piece:02d} -> "
            f"{game.piece_name(piece)}"
        )


def ask_position():
    row = int(input("Linha (0-3): "))
    col = int(input("Coluna (0-3): "))

    return row, col


def ask_next_piece(game):
    show_available_pieces_with_names(game)

    piece = int(
        input("\nEscolha a próxima peça para o adversário: ")
    )

    return piece


def human_turn(game):
    row, col = ask_position()
    game.place_piece(row, col)

    if game.winner() or game.full():
        return

    next_piece = ask_next_piece(game)
    game.select_piece(next_piece)


def ai_turn(game, agent):
    print("\nIA pensando...")

    move = agent.choose_move(game)

    if move is None:
        return

    position, next_piece = move
    row, col = position

    print(
        f"IA colocou a peça "
        f"{game.current_piece:02d} -> "
        f"{game.piece_name(game.current_piece)} "
        f"em ({row}, {col})"
    )

    game.make_move(move)

    if next_piece is not None:
        print(
            f"IA escolheu para você a peça "
            f"{next_piece:02d} -> "
            f"{game.piece_name(next_piece)}"
        )


def is_human_player(player, mode):
    if mode == "1":
        return True

    if mode in ["2", "3"] and player == 1:
        return True

    return False


def create_agent(mode):
    if mode == "2":
        return MinimaxQuartoAgent(depth=2)

    if mode == "3":
        return MCTSQuartoAgent(iterations=500)

    return None


def main():
    game = BoardQuarto()

    show_header()

    mode = ask_game_mode()

    agent = create_agent(mode)

    choose_first_piece(game)

    current_player = 1

    while True:
        print("\n----------------------")
        print(f"Turno do jogador {current_player}")

        game.print_board()

        print(f"\nPeça obrigatória: {game.current_piece}")

        if game.current_piece is not None:
            print(game.piece_name(game.current_piece))

        try:
            if is_human_player(current_player, mode):
                human_turn(game)

            else:
                ai_turn(game, agent)

        except Exception as error:
            print(f"\nErro: {error}")
            continue

        if game.winner():
            game.print_board()
            print(f"\nJogador {current_player} venceu!")
            break

        if game.full():
            game.print_board()
            print("\nEmpate!")
            break

        current_player = switch_player(current_player)


if __name__ == "__main__":
    main()