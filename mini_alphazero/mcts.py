import math

import numpy as np


class MCTS:
    def __init__(
        self,
        game,
        net,
        c_puct=1.5,
        num_sims=100,
        dirichlet_alpha=0.3,
        dirichlet_eps=0.25,
    ):
        self.game = game
        self.net = net
        self.c_puct = c_puct
        self.num_sims = num_sims
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps

        self.Qsa = {}
        self.Nsa = {}
        self.Ns = {}
        self.Ps = {}
        self.Es = {}
        self.Vs = {}

    def get_action_probs(self, canonical_board, temp=1.0, add_noise=False):
        state = self.game.string_rep(canonical_board)

        for simulation in range(self.num_sims):
            self._search(
                canonical_board,
                root=(simulation == 0 and add_noise),
            )

        counts = np.array([
            self.Nsa.get((state, action), 0)
            for action in range(self.game.action_size)
        ], dtype=np.float64)

        if temp == 0:
            best_actions = np.flatnonzero(counts == counts.max())
            probs = np.zeros_like(counts)
            probs[np.random.choice(best_actions)] = 1.0
            return probs

        counts = counts ** (1.0 / temp)
        total = counts.sum()
        if total == 0:
            valid_moves = self.game.get_valid_moves(canonical_board)
            return valid_moves / valid_moves.sum()
        return counts / total

    def _get_network_policy(self, board):
        policy, value = self.net.predict(board)
        valid_moves = self.game.get_valid_moves(board)
        policy = policy * valid_moves

        total = policy.sum()
        if total > 0:
            policy /= total
        else:
            policy = valid_moves / valid_moves.sum()

        return policy, valid_moves, value

    def _add_root_noise(self, state, policy, valid_moves):
        if not (self.dirichlet_eps > 0):
            return policy

        noise = np.random.dirichlet([
            self.dirichlet_alpha
        ] * len(policy))
        noisy_policy = (
            (1 - self.dirichlet_eps) * policy
            + self.dirichlet_eps * noise
        )
        noisy_policy = noisy_policy * valid_moves
        return noisy_policy / noisy_policy.sum()

    def _select_action(self, state, policy, valid_moves):
        best_score = -float("inf")
        best_action = -1
        sqrt_visit_count = math.sqrt(self.Ns[state] + 1e-8)

        for action in range(self.game.action_size):
            if not valid_moves[action]:
                continue

            key = (state, action)
            action_value = self.Qsa.get(key, 0.0)
            visit_count = self.Nsa.get(key, 0)
            exploration = (
                self.c_puct
                * policy[action]
                * sqrt_visit_count
                / (1 + visit_count)
            )
            score = action_value + exploration
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _update_action(self, state, action, value):
        key = (state, action)
        if key in self.Qsa:
            old_total = self.Nsa[key] * self.Qsa[key]
            self.Nsa[key] += 1
            self.Qsa[key] = (old_total + value) / self.Nsa[key]
        else:
            self.Qsa[key] = value
            self.Nsa[key] = 1

    def _search(self, board, root=False):
        state = self.game.string_rep(board)

        if state not in self.Es:
            self.Es[state] = self.game.get_game_ended(board, 1)
        if self.Es[state] != 0:
            return -self.Es[state]

        if state not in self.Ps:
            policy, valid_moves, value = self._get_network_policy(board)
            self.Ps[state] = policy
            self.Vs[state] = valid_moves
            self.Ns[state] = 0
            return -value

        policy = self.Ps[state]
        valid_moves = self.Vs[state]
        if root:
            policy = self._add_root_noise(state, policy, valid_moves)

        action = self._select_action(state, policy, valid_moves)
        next_board = self.game.get_next_state(board, 1, action)
        next_board = self.game.get_canonical_form(next_board, -1)

        value = self._search(next_board)
        self._update_action(state, action, value)
        self.Ns[state] += 1
        return -value
