import argparse
import os

import numpy as np

from game import TicTacToe
from mcts import MCTS
from network import PolicyValueNet


def print_board(game, board):
    print()
    print(game.display(board))
    print()


def parse_human_move(raw_move):
    raw_move = raw_move.strip()
    if "," in raw_move:
        row, column = (
            int(value)
            for value in raw_move.split(",", maxsplit=1)
        )
        return row * 3 + column
    return int(raw_move)


def get_human_move(game, board):
    valid_actions = np.flatnonzero(game.get_valid_moves(board))
    valid_list = [int(action) for action in valid_actions]

    while True:
        prompt = f"Your move {valid_list} (row,col or 0-8): "
        raw_move = input(prompt)
        try:
            action = parse_human_move(raw_move)
        except ValueError:
            print("Could not parse that, try again.")
            continue

        if action in valid_list:
            return action
        print("Illegal move, try again.")


def load_network(game, checkpoint):
    net = PolicyValueNet(game.board_size, game.action_size)
    if os.path.exists(checkpoint):
        net.load(checkpoint)
        print(f"Loaded trained weights from {checkpoint}")
    else:
        print(
            f"Checkpoint not found: {checkpoint}. "
            "The AI will use untrained weights."
        )
    return net


def main():
    parser = argparse.ArgumentParser(
        description="Play Tic-Tac-Toe against the trained agent"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(
            os.path.dirname(__file__),
            "checkpoints",
            "best.npz",
        ),
    )
    parser.add_argument("--sims", type=int, default=150)
    parser.add_argument(
        "--human-second",
        action="store_true",
        help="Let the AI make the first move",
    )
    args = parser.parse_args()

    game = TicTacToe()
    net = load_network(game, args.checkpoint)
    board = game.get_init_board()
    human_player = -1 if args.human_second else 1
    current_player = 1

    print("Board positions are numbered 0-8:")
    print(" 0 1 2\n 3 4 5\n 6 7 8\n")

    while True:
        print_board(game, board)
        canonical = game.get_canonical_form(board, current_player)

        if current_player == human_player:
            action = get_human_move(game, canonical)
        else:
            mcts = MCTS(
                game,
                net,
                num_sims=args.sims,
                dirichlet_eps=0.0,
            )
            policy = mcts.get_action_probs(canonical, temp=0)
            action = int(np.argmax(policy))
            print(f"AI plays {action}")

        board = game.get_next_state(board, current_player, action)
        ended = game.get_game_ended(board, current_player)

        if ended != 0:
            print_board(game, board)
            if ended == 1e-4:
                print("It's a draw!")
            elif current_player == human_player:
                print("You win!")
            else:
                print("The AI wins!")
            break

        current_player = -current_player


if __name__ == "__main__":
    main()
