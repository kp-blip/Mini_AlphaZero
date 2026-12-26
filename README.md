# Mini AlphaZero

Mini AlphaZero is a small Tic-Tac-Toe project that combines Monte Carlo Tree
Search (MCTS) with a NumPy policy-and-value neural network. It trains by
self-play and exposes the trained AI through a small Flask web server.

The project also includes a terminal player and training/evaluation scripts.

## Project structure

```text
mini_alphazero/
  game.py         Tic-Tac-Toe rules and board representation
  mcts.py         Monte Carlo Tree Search
  network.py      NumPy policy/value network
  self_play.py    Generates training games
  train.py        Training and arena evaluation loop
  evaluate.py     Match helpers and minimax player
  play.py         Terminal game player
  checkpoints/    Saved network weights
web/
  index.html      Browser UI
  app.js          Browser game logic
  style.css       UI styles
server.py         Flask API and web server
START.bat         Windows helper to install dependencies and start the app
```

## Run locally

Python 3.10 or newer is recommended.

### Windows: START.bat

From the project folder, double-click `START.bat` or run:

```bat
START.bat
```

The script installs the dependencies, starts the server, and opens
`http://localhost:5000` in your browser.

### Direct Python command

Create and activate a virtual environment if desired, then install the
dependencies:

```bash
python -m pip install -r requirements.txt
python server.py
```

Open `http://localhost:5000`.

## Train or play from the terminal

Run a training session:

```bash
python mini_alphazero/train.py
```

Play against the saved checkpoint:

```bash
python mini_alphazero/play.py
```

Useful options are available through `--help`, for example:

```bash
python mini_alphazero/train.py --iterations 25 --sims 100
python mini_alphazero/play.py --sims 200 --human-second
python server.py --sims 200 --port 8080
```
