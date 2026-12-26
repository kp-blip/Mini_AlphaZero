import argparse
import copy
import os
import time
from collections import deque

import numpy as np

from evaluate import MinimaxPlayer, mcts_player, play_match, random_player
from game import TicTacToe
from network import PolicyValueNet
from self_play import execute_self_play_game


def collect_examples(game, net, games_per_iter, sims):
    examples = []
    for _ in range(games_per_iter):
        examples.extend(
            execute_self_play_game(game, net, num_sims=sims)
        )
    return examples


def train_challenger(challenger, data, epochs, batch_size, lr):
    policy_loss = 0.0
    value_loss = 0.0

    for _ in range(epochs):
        np.random.shuffle(data)
        for start in range(0, len(data), batch_size):
            batch = data[start:start + batch_size]
            boards = np.array([item[0] for item in batch])
            policies = np.array([item[1] for item in batch])
            values = np.array([item[2] for item in batch])
            policy_loss, value_loss = challenger.train_step(
                boards,
                policies,
                values,
                lr=lr,
            )

    return policy_loss, value_loss


def challenger_win_fraction(game, challenger, best_net, sims, games):
    challenger_play = mcts_player(game, challenger, num_sims=sims)
    best_play = mcts_player(game, best_net, num_sims=sims)
    challenger_wins, best_wins, draws = play_match(
        game,
        challenger_play,
        best_play,
        num_games=games,
    )
    decisive_games = challenger_wins + best_wins
    if decisive_games == 0:
        win_fraction = 0.5
    else:
        win_fraction = challenger_wins / decisive_games
    return challenger_wins, best_wins, draws, win_fraction


def evaluate_final_network(game, net, sims, verbose):
    if verbose:
        print("\nEvaluating against perfect play...")

    minimax = MinimaxPlayer(game)
    agent_play = mcts_player(game, net, num_sims=max(100, sims))
    minimax_play = minimax.play

    wins, losses, draws = play_match(
        game,
        agent_play,
        minimax_play,
        num_games=20,
    )
    if verbose:
        print(
            f"vs Minimax: {wins} wins, {losses} losses, {draws} draws"
        )

    wins, losses, draws = play_match(
        game,
        agent_play,
        random_player(game),
        num_games=20,
    )
    if verbose:
        print(f"vs Random:  {wins} wins, {losses} losses, {draws} draws")


def train(
    iterations=15,
    games_per_iter=25,
    sims=60,
    arena_sims=60,
    arena_games=20,
    win_frac_to_accept=0.55,
    epochs=5,
    batch_size=64,
    lr=1e-3,
    replay_buffer_size=20000,
    checkpoint_dir=None,
    seed=0,
    verbose=True,
):
    np.random.seed(seed)
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(
            os.path.dirname(__file__),
            "checkpoints",
        )
    os.makedirs(checkpoint_dir, exist_ok=True)
    game = TicTacToe()
    best_net = PolicyValueNet(
        game.board_size,
        game.action_size,
        seed=seed,
    )
    replay_buffer = deque(maxlen=replay_buffer_size)

    for iteration in range(1, iterations + 1):
        started_at = time.time()

        new_examples = collect_examples(
            game,
            best_net,
            games_per_iter,
            sims,
        )
        replay_buffer.extend(new_examples)

        challenger = copy.deepcopy(best_net)
        data = list(replay_buffer)
        policy_loss, value_loss = train_challenger(
            challenger,
            data,
            epochs,
            batch_size,
            lr,
        )

        (
            challenger_wins,
            best_wins,
            draws,
            win_fraction,
        ) = challenger_win_fraction(
            game,
            challenger,
            best_net,
            arena_sims,
            arena_games,
        )

        decisive_games = challenger_wins + best_wins
        accepted = (
            decisive_games == 0
            or win_fraction >= win_frac_to_accept
        )
        if accepted:
            best_net = challenger
            checkpoint_path = os.path.join(
                checkpoint_dir,
                "best.npz",
            )
            best_net.save(checkpoint_path)

        if verbose:
            elapsed = time.time() - started_at
            status = "accepted" if accepted else "rejected"
            print(
                f"[iter {iteration:3d}/{iterations}] "
                f"buffer={len(replay_buffer):5d} "
                f"p_loss={policy_loss:.3f} "
                f"v_loss={value_loss:.3f} "
                f"arena: {challenger_wins}-{best_wins}-{draws} "
                f"-> {status} ({elapsed:.1f}s)"
            )

    evaluate_final_network(game, best_net, sims, verbose)
    return best_net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a Mini-AlphaZero Tic-Tac-Toe agent"
    )
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--games-per-iter", type=int, default=25)
    parser.add_argument("--sims", type=int, default=60)
    parser.add_argument("--arena-sims", type=int, default=60)
    parser.add_argument("--arena-games", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train(
        iterations=args.iterations,
        games_per_iter=args.games_per_iter,
        sims=args.sims,
        arena_sims=args.arena_sims,
        arena_games=args.arena_games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
