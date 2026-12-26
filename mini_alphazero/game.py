import numpy as np


BOARD_SIZE = 3


class TicTacToe:
    action_size = BOARD_SIZE * BOARD_SIZE
    board_size = BOARD_SIZE * BOARD_SIZE

    def get_init_board(self):
        return np.zeros(self.board_size, dtype=np.int8)

    def get_valid_moves(self, board):
        return board == 0

    def get_next_state(self, board, player, action):
        next_board = board.copy()
        next_board[action] = player
        return next_board

    def _lines(self):
        indices = np.arange(self.board_size).reshape(BOARD_SIZE, BOARD_SIZE)
        lines = []
        lines.extend(indices[row, :].tolist() for row in range(BOARD_SIZE))
        lines.extend(indices[:, column].tolist() for column in range(BOARD_SIZE))
        lines.append([indices[i, i] for i in range(BOARD_SIZE)])
        lines.append([
            indices[i, BOARD_SIZE - 1 - i]
            for i in range(BOARD_SIZE)
        ])
        return lines

    def _has_won(self, board, player):
        return any(
            all(board[index] == player for index in line)
            for line in self._lines()
        )

    def get_game_ended(self, board, player):
        if self._has_won(board, player):
            return 1
        if self._has_won(board, -player):
            return -1
        if not np.any(board == 0):
            return 1e-4
        return 0

    def get_canonical_form(self, board, player):
        return board * player

    def get_symmetries(self, board, policy):
        board_grid = board.reshape(BOARD_SIZE, BOARD_SIZE)
        policy_grid = np.array(policy).reshape(BOARD_SIZE, BOARD_SIZE)
        symmetries = []

        for rotations in range(4):
            rotated_board = np.rot90(board_grid, rotations)
            rotated_policy = np.rot90(policy_grid, rotations)
            symmetries.append((
                rotated_board.flatten(),
                rotated_policy.flatten().tolist(),
            ))
            symmetries.append((
                np.fliplr(rotated_board).flatten(),
                np.fliplr(rotated_policy).flatten().tolist(),
            ))

        return symmetries

    def string_rep(self, board):
        return board.tobytes()

    def display(self, board):
        symbols = {1: "X", -1: "O", 0: "."}
        rows = [
            " ".join(
                symbols[int(value)]
                for value in board[row_start:row_start + BOARD_SIZE]
            )
            for row_start in range(0, self.board_size, BOARD_SIZE)
        ]
        return "\n".join(rows)
