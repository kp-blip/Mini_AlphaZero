import numpy as np


class MinimaxPlayer:
    def __init__(self, game):
        self.game = game

    def _minimax(self, board_tuple, player):
        board = np.array(board_tuple, dtype=np.int8)
        ended = self.game.get_game_ended(board, player)
        if ended != 0:
            return ended, None

        best_value = -2
        best_action = None
        valid_actions = np.flatnonzero(self.game.get_valid_moves(board))

        for action in valid_actions:
            next_board = self.game.get_next_state(board, player, action)
            value, _ = self._minimax(tuple(next_board.tolist()), -player)
            value = -value
            if value > best_value:
                best_value = value
                best_action = action

        return best_value, best_action

    def play(self, canonical_board):
        _, action = self._minimax(tuple(canonical_board.tolist()), 1)
        return action


def random_player(game):
    def play(canonical_board):
        valid_actions = np.flatnonzero(
            game.get_valid_moves(canonical_board)
        )
        return int(np.random.choice(valid_actions))

    return play


def mcts_player(game, net, num_sims=100, c_puct=1.5):
    from mcts import MCTS

    def play(canonical_board):
        mcts = MCTS(
            game,
            net,
            c_puct=c_puct,
            num_sims=num_sims,
            dirichlet_eps=0.0,
        )
        policy = mcts.get_action_probs(canonical_board, temp=0)
        return int(np.argmax(policy))

    return play


def play_match(game, player1, player2, num_games=20):
    player1_wins = 0
    player2_wins = 0
    draws = 0

    for game_number in range(num_games):
        board = game.get_init_board()
        if game_number % 2 == 0:
            players = {1: player1, -1: player2}
        else:
            players = {1: player2, -1: player1}
        current_player = 1

        while True:
            canonical = game.get_canonical_form(board, current_player)
            action = players[current_player](canonical)
            board = game.get_next_state(board, current_player, action)
            ended = game.get_game_ended(board, current_player)

            if ended == 0:
                current_player = -current_player
                continue

            if ended == 1e-4:
                draws += 1
            else:
                winner = (
                    players[current_player]
                    if ended == 1
                    else players[-current_player]
                )
                if winner is player1:
                    player1_wins += 1
                else:
                    player2_wins += 1
            break

    return player1_wins, player2_wins, draws
