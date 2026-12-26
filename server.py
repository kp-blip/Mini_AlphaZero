import argparse
import os
import sys

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.join(PROJECT_DIR, "mini_alphazero")
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)

from game import TicTacToe
from mcts import MCTS
from network import PolicyValueNet


app = Flask(__name__, static_folder="web", static_url_path="")
CORS(app)

game = TicTacToe()
board = game.get_init_board()
current_player = 1
game_over = False
human_player = 1
network = None
simulations = 150
move_history = []


def load_network(checkpoint_path, sims):
    global network, simulations
    simulations = sims
    network = PolicyValueNet(game.board_size, game.action_size)

    if os.path.exists(checkpoint_path):
        network.load(checkpoint_path)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print(
            f"Checkpoint not found: {checkpoint_path}. "
            "Using untrained weights."
        )


def get_network_visuals(board_state, player):
    if network is None:
        return None, None

    try:
        canonical = game.get_canonical_form(board_state, player)
        policy, value = network.predict(canonical)
        valid_moves = game.get_valid_moves(board_state)
        policy = policy * valid_moves

        total = policy.sum()
        if total > 0:
            policy /= total

        return policy.tolist(), float(value)
    except (ValueError, IndexError, KeyError) as error:
        print(f"Could not calculate network visuals: {error}")
        return None, None


def board_to_json(board_state, player, history=None):
    ended = game.get_game_ended(board_state, player)
    valid_moves = game.get_valid_moves(board_state).tolist()
    policy, value = get_network_visuals(board_state, player)

    if ended == 1:
        winner = int(player)
    elif ended == -1:
        winner = int(-player)
    else:
        winner = None

    return {
        "board": board_state.tolist(),
        "current_player": int(player),
        "valid_moves": valid_moves,
        "game_ended": float(ended),
        "is_draw": bool(ended == 1e-4),
        "winner": winner,
        "policy": policy,
        "value": value,
        "move_history": history or [],
    }


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/state", methods=["GET"])
def get_state():
    return jsonify(
        board_to_json(board, current_player, move_history)
    )


@app.route("/api/reset", methods=["POST"])
def reset():
    global board
    global current_player
    global game_over
    global human_player
    global move_history

    board = game.get_init_board()
    current_player = 1
    game_over = False
    move_history = []

    data = request.get_json(silent=True) or {}
    human_player = 1 if data.get("human_first", True) else -1

    return jsonify({
        "ok": True,
        "human_player": human_player,
        **board_to_json(board, current_player, move_history),
    })


@app.route("/api/move", methods=["POST"])
def human_move():
    global board
    global current_player
    global game_over
    global move_history

    if game_over:
        return jsonify({"error": "Game is over. Reset first."}), 400

    data = request.get_json(silent=True) or {}
    try:
        action = int(data.get("action", -1))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid action"}), 400

    valid_moves = game.get_valid_moves(board)
    if (
        action < 0
        or action >= game.action_size
        or not valid_moves[action]
    ):
        return jsonify({"error": f"Invalid action {action}"}), 400

    move_history.append({
        "player": int(current_player),
        "action": action,
    })
    board = game.get_next_state(board, current_player, action)

    ended = game.get_game_ended(board, current_player)
    if ended != 0:
        game_over = True

    current_player = -current_player
    return jsonify(
        board_to_json(board, current_player, move_history)
    )


@app.route("/api/ai_move", methods=["POST"])
def ai_move():
    global board
    global current_player
    global game_over
    global move_history

    if game_over:
        return jsonify({"error": "Game is over. Reset first."}), 400

    canonical = game.get_canonical_form(board, current_player)
    mcts = MCTS(
        game,
        network,
        num_sims=simulations,
        dirichlet_eps=0.0,
    )
    policy = mcts.get_action_probs(canonical, temp=0)
    action = int(np.argmax(policy))

    move_history.append({
        "player": int(current_player),
        "action": action,
        "ai": True,
    })
    board = game.get_next_state(board, current_player, action)

    ended = game.get_game_ended(board, current_player)
    if ended != 0:
        game_over = True

    current_player = -current_player
    return jsonify({
        "ai_action": action,
        "pi": policy.tolist(),
        **board_to_json(board, current_player, move_history),
    })


@app.route("/api/checkpoint_info", methods=["GET"])
def checkpoint_info():
    checkpoint = os.path.join(
        PROJECT_DIR,
        "mini_alphazero",
        "checkpoints",
        "best.npz",
    )
    return jsonify({
        "checkpoint_exists": os.path.exists(checkpoint),
        "sims": simulations,
        "model": "PolicyValueNet (2-layer MLP, hidden=64)",
        "game": "Tic-Tac-Toe 3x3",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mini AlphaZero web server")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--sims",
        type=int,
        default=150,
        help="MCTS simulations per AI move",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(
            PROJECT_DIR,
            "mini_alphazero",
            "checkpoints",
            "best.npz",
        ),
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    load_network(args.checkpoint, args.sims)

    print(
        f"Mini AlphaZero is running at "
        f"http://localhost:{args.port}"
    )
    app.run(host="0.0.0.0", port=args.port, debug=args.debug)
