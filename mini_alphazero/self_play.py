import numpy as np

from mcts import MCTS


def execute_self_play_game(
    game,
    net,
    num_sims=100,
    c_puct=1.5,
    temp_threshold=6,
    use_symmetries=True,
):
    mcts = MCTS(game, net, c_puct=c_puct, num_sims=num_sims)
    board = game.get_init_board()
    player = 1
    move_count = 0
    trajectory = []

    while True:
        canonical = game.get_canonical_form(board, player)
        temperature = 1.0 if move_count < temp_threshold else 0.0
        policy = mcts.get_action_probs(
            canonical,
            temp=temperature,
            add_noise=(move_count == 0),
        )

        if use_symmetries:
            positions = game.get_symmetries(canonical, policy)
            trajectory.extend(
                (sym_board, sym_policy, player)
                for sym_board, sym_policy in positions
            )
        else:
            trajectory.append((canonical, policy, player))

        action = np.random.choice(len(policy), p=policy)
        board = game.get_next_state(board, player, action)
        ended = game.get_game_ended(board, player)

        if ended != 0:
            examples = []
            for position, position_policy, position_player in trajectory:
                value = ended if position_player == player else -ended
                examples.append((position, position_policy, value))
            return examples

        player = -player
        move_count += 1
