const API = '/api';

const state = {
  board: new Array(9).fill(0),
  currentPlayer: 1,
  validMoves: new Array(9).fill(0),
  gameEnded: 0,
  isDraw: false,
  winner: null,
  policy: null,
  value: null,
  humanPlayer: 1,
  moveHistory: [],
  scores: { wins: 0, aiWins: 0, draws: 0 },
  hintActive: -1,
  connected: false,
  scoredGame: false,
};

const $ = (id) => document.getElementById(id);
const cells = Array.from(document.querySelectorAll('.cell'));
const statusDot = $('status-dot');
const statusText = $('status-text');
const turnText = $('turn-text');
const turnIndicator = $('turn-indicator');
const valueBar = $('value-bar');
const valueNumber = $('value-number');
const heatmapCells = document.querySelectorAll('.hm-cell');
const moveHistoryElement = $('move-history');
const thinkingOverlay = $('thinking-overlay');
const resultOverlay = $('result-overlay');
const resultEmoji = $('result-emoji');
const resultTitle = $('result-title');
const resultSubtitle = $('result-subtitle');
const badgeHuman = $('badge-human');
const badgeAI = $('badge-ai');

async function apiFetch(path, options = {}) {
  try {
    const response = await fetch(API + path, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
    });
    return await response.json();
  } catch {
    return null;
  }
}

async function checkConnection() {
  const info = await apiFetch('/checkpoint_info');
  if (info) {
    state.connected = true;
    statusDot.classList.add('connected');
    statusText.textContent = 'AI Ready';
    $('stat-sims').textContent = info.sims;
  } else {
    state.connected = false;
    statusDot.classList.remove('connected');
    statusText.textContent = 'Server offline — run server.py';
  }
}

function renderBoard(data) {
  if (!data) return;

  Object.assign(state, {
    board: data.board,
    currentPlayer: data.current_player,
    validMoves: data.valid_moves,
    gameEnded: data.game_ended,
    isDraw: data.is_draw,
    winner: data.winner,
    policy: data.policy,
    value: data.value,
    moveHistory: data.move_history || [],
  });

  renderCells();
  updateValueMeter();
  updateHeatmap();
  updateTurnIndicator();
  updateBadges();
  updateMoveHistory();

  if (state.gameEnded !== 0) {
    showResult();
  } else {
    state.scoredGame = false;
    resultOverlay.classList.remove('visible');
  }
}

function renderCells() {
  cells.forEach((cell, index) => {
    cell.innerHTML = '';
    cell.classList.remove(
      'valid-hover',
      'winner-cell',
      'hint-active',
    );

    const value = state.board[index];
    if (value !== 0) {
      const mark = document.createElement('div');
      mark.className = 'cell-mark';

      const inner = document.createElement('div');
      inner.className = value === 1 ? 'mark-x' : 'mark-o';
      mark.appendChild(inner);
      cell.appendChild(mark);
      cell.setAttribute(
        'aria-label',
        `Cell ${index} ${value === 1 ? 'X' : 'O'}`,
      );
    } else {
      const hint = document.createElement('div');
      hint.className = 'hint-dot';
      cell.appendChild(hint);
      cell.setAttribute('aria-label', `Cell ${index} empty`);
    }

    const isHumanTurn =
      state.validMoves[index]
      && !state.gameEnded
      && state.currentPlayer === state.humanPlayer;
    if (isHumanTurn) {
      cell.classList.add('valid-hover');
    }
    if (index === state.hintActive && state.validMoves[index]) {
      cell.classList.add('hint-active');
    }
  });
}

function updateValueMeter() {
  if (state.value === null) {
    valueBar.style.width = '0%';
    valueBar.style.left = '50%';
    valueNumber.textContent = '—';
    return;
  }

  const value = state.value;
  const width = Math.abs(value) * 45;
  valueNumber.textContent = value.toFixed(2);
  valueNumber.style.color =
    value > 0.1
      ? 'var(--clr-o)'
      : value < -0.1
        ? 'var(--clr-x)'
        : 'var(--clr-accent)';

  if (value >= 0) {
    valueBar.style.left = '50%';
  } else {
    valueBar.style.left = `${50 - width}%`;
  }
  valueBar.style.width = `${width}%`;
  valueBar.style.background =
    value >= 0
      ? 'linear-gradient(90deg, var(--clr-o), var(--clr-accent))'
      : 'linear-gradient(90deg, var(--clr-x), var(--clr-accent))';
}

function updateHeatmap() {
  heatmapCells.forEach((cell, index) => {
    if (!state.policy) {
      cell.style.background = 'rgba(255,255,255,0.04)';
      return;
    }

    const maximum = Math.max(...state.policy, 0.0001);
    const priority = state.policy[index] / maximum;
    const alpha = priority * 0.8 + 0.05;
    const hue = 270 - priority * 200;
    cell.style.background =
      `hsla(${hue}, 80%, 65%, ${alpha})`;
    cell.style.borderColor =
      `hsla(${hue}, 80%, 65%, ${alpha * 0.6})`;
    cell.title = `P=${(state.policy[index] * 100).toFixed(1)}%`;
  });
}

function updateTurnIndicator() {
  if (state.gameEnded) {
    turnText.textContent = 'Game Over';
    turnIndicator.querySelector('.turn-dot').style.background =
      'var(--clr-text-3)';
    return;
  }

  const isHumanTurn = state.currentPlayer === state.humanPlayer;
  turnText.textContent =
    isHumanTurn ? 'Your turn' : 'AI is thinking…';
  turnIndicator.querySelector('.turn-dot').style.background =
    isHumanTurn ? 'var(--clr-x)' : 'var(--clr-o)';
}

function updateBadges() {
  badgeHuman.classList.toggle(
    'active-badge',
    state.currentPlayer === state.humanPlayer && !state.gameEnded,
  );
  badgeAI.classList.toggle(
    'active-badge',
    state.currentPlayer !== state.humanPlayer && !state.gameEnded,
  );
}

function updateMoveHistory() {
  if (!state.moveHistory.length) {
    moveHistoryElement.innerHTML =
      '<div class="history-empty">No moves yet</div>';
    return;
  }

  const rows = state.moveHistory.map((move, index) => {
    const isHuman = move.player === state.humanPlayer;
    const symbol = isHuman ? 'X' : 'O';
    const styleClass = isHuman ? 'h-human' : 'h-ai';
    const row = Math.floor(move.action / 3) + 1;
    const column = (move.action % 3) + 1;
    return `
      <div class="history-item ${styleClass}">
        <span class="h-player">${symbol}</span>
        <span class="h-pos">r${row}c${column}</span>
        <span style="color:var(--clr-text-3);margin-left:auto;font-size:0.65rem">
          #${index + 1}
        </span>
      </div>`;
  });
  moveHistoryElement.innerHTML = rows.join('');
  moveHistoryElement.scrollTop = moveHistoryElement.scrollHeight;
}

function showResult() {
  if (state.scoredGame) return;
  state.scoredGame = true;
  resultOverlay.classList.add('visible');
  highlightWinner();

  if (state.isDraw) {
    resultEmoji.textContent = '🤝';
    resultTitle.textContent = "It's a Draw!";
    resultTitle.style.color = 'var(--clr-draw)';
    resultSubtitle.textContent =
      'Perfect play! Neither side could win.';
    state.scores.draws++;
  } else if (state.winner === state.humanPlayer) {
    resultEmoji.textContent = '🏆';
    resultTitle.textContent = 'You Win!';
    resultTitle.style.color = 'var(--clr-win)';
    resultSubtitle.textContent = 'You beat the AI!';
    state.scores.wins++;
    launchConfetti();
  } else {
    resultEmoji.textContent = '🤖';
    resultTitle.textContent = 'AI Wins!';
    resultTitle.style.color = 'var(--clr-loss)';
    resultSubtitle.textContent =
      'The neural network found the best move.';
    state.scores.aiWins++;
  }

  $('total-wins').textContent = state.scores.wins;
  $('total-ai-wins').textContent = state.scores.aiWins;
  $('total-draws').textContent = state.scores.draws;
  $('score-human').textContent = state.scores.wins;
  $('score-ai').textContent = state.scores.aiWins;
  updateWinRate();
}

function highlightWinner() {
  const lines = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
  ];

  for (const line of lines) {
    const values = line.map((index) => state.board[index]);
    if (
      values[0] !== 0
      && values[0] === values[1]
      && values[1] === values[2]
    ) {
      line.forEach((index) => {
        cells[index].classList.add('winner-cell');
      });
      break;
    }
  }
}

function updateWinRate() {
  const { wins, aiWins, draws } = state.scores;
  const total = wins + aiWins + draws;
  if (total === 0) return;

  const percentages = {
    win: (wins / total * 100).toFixed(0),
    draw: (draws / total * 100).toFixed(0),
    loss: (aiWins / total * 100).toFixed(0),
  };
  $('wr-win').style.width = `${percentages.win}%`;
  $('wr-draw').style.width = `${percentages.draw}%`;
  $('wr-loss').style.width = `${percentages.loss}%`;
  $('wr-pct-win').textContent = `${percentages.win}%`;
  $('wr-pct-draw').textContent = `${percentages.draw}%`;
  $('wr-pct-loss').textContent = `${percentages.loss}%`;
}

function launchConfetti() {
  const canvas = $('particles-canvas');
  const context = canvas.getContext('2d');
  const colors = ['#60a5fa', '#f472b6', '#a78bfa', '#fbbf24', '#34d399'];
  const particles = Array.from({ length: 60 }, () => ({
    x: Math.random() * canvas.width,
    y: -20,
    vx: (Math.random() - 0.5) * 4,
    vy: Math.random() * 4 + 2,
    color: colors[Math.floor(Math.random() * colors.length)],
    size: Math.random() * 8 + 4,
    angle: Math.random() * 360,
    spin: (Math.random() - 0.5) * 10,
  }));

  let frame = 0;
  function draw() {
    if (frame++ > 120) return;
    context.clearRect(0, 0, canvas.width, canvas.height);
    drawParticleBackground();
    particles.forEach((particle) => {
      particle.x += particle.vx;
      particle.y += particle.vy;
      particle.vy += 0.08;
      particle.angle += particle.spin;
      context.save();
      context.translate(particle.x, particle.y);
      context.rotate(particle.angle * Math.PI / 180);
      context.fillStyle = particle.color;
      context.globalAlpha = Math.max(0, 1 - frame / 120);
      context.fillRect(
        -particle.size / 2,
        -particle.size / 2,
        particle.size,
        particle.size,
      );
      context.restore();
    });
    requestAnimationFrame(draw);
  }
  draw();
}

async function humanMove(index) {
  if (state.gameEnded) return;
  if (state.currentPlayer !== state.humanPlayer) return;
  if (!state.validMoves[index]) return;
  if (!state.connected) {
    alert('Server is offline. Run: python server.py');
    return;
  }

  state.hintActive = -1;
  const data = await apiFetch('/move', {
    method: 'POST',
    body: JSON.stringify({ action: index }),
  });
  renderBoard(data);

  if (
    data
    && !data.game_ended
    && data.current_player !== state.humanPlayer
  ) {
    await triggerAIMove();
  }
}

async function triggerAIMove() {
  if (!state.connected) return;

  thinkingOverlay.classList.add('visible');
  await new Promise((resolve) => setTimeout(resolve, 300));
  const data = await apiFetch('/ai_move', { method: 'POST' });
  thinkingOverlay.classList.remove('visible');
  if (data) renderBoard(data);
}

window.showHint = function () {
  if (state.gameEnded || state.currentPlayer !== state.humanPlayer) return;
  if (!state.policy) return;

  let bestIndex = -1;
  let bestProbability = -1;
  state.policy.forEach((probability, index) => {
    if (
      state.validMoves[index]
      && probability > bestProbability
    ) {
      bestProbability = probability;
      bestIndex = index;
    }
  });

  if (bestIndex >= 0) {
    state.hintActive = bestIndex;
    renderCells();
    setTimeout(() => {
      if (state.hintActive === bestIndex) {
        state.hintActive = -1;
        renderCells();
      }
    }, 2000);
  }
};

let humanFirst = true;

window.resetGame = async function () {
  if (!state.connected) {
    alert(
      'Server is offline. Run:\n\n'
      + 'cd "mini alphazero"\n'
      + 'python server.py',
    );
    return;
  }

  state.hintActive = -1;
  state.scoredGame = false;
  resultOverlay.classList.remove('visible');
  thinkingOverlay.classList.remove('visible');

  const data = await apiFetch('/reset', {
    method: 'POST',
    body: JSON.stringify({ human_first: humanFirst }),
  });
  if (data) {
    state.humanPlayer = data.human_player;
    renderBoard(data);
    if (!humanFirst) await triggerAIMove();
  }
};

window.setHumanFirst = function (first) {
  humanFirst = first;
  $('toggle-first').classList.toggle('active', first);
  $('toggle-second').classList.toggle('active', !first);
  resetGame();
};

cells.forEach((cell) => {
  const index = parseInt(cell.dataset.idx, 10);
  cell.addEventListener('click', () => humanMove(index));
  cell.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      humanMove(index);
    }
  });
});

const canvas = $('particles-canvas');
const particleContext = canvas.getContext('2d');

function resizeCanvas() {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
}

resizeCanvas();
window.addEventListener('resize', resizeCanvas);

const particles = Array.from({ length: 60 }, () => ({
  x: Math.random() * window.innerWidth,
  y: Math.random() * window.innerHeight,
  vx: (Math.random() - 0.5) * 0.3,
  vy: (Math.random() - 0.5) * 0.3,
  radius: Math.random() * 1.5 + 0.5,
  color: [
    'rgba(96,165,250,',
    'rgba(244,114,182,',
    'rgba(167,139,250,',
  ][Math.floor(Math.random() * 3)],
}));

function drawParticleBackground() {
  particleContext.clearRect(0, 0, canvas.width, canvas.height);

  for (let i = 0; i < particles.length; i++) {
    for (let j = i + 1; j < particles.length; j++) {
      const first = particles[i];
      const second = particles[j];
      const dx = first.x - second.x;
      const dy = first.y - second.y;
      const distance = Math.sqrt(dx * dx + dy * dy);

      if (distance < 130) {
        const alpha = (1 - distance / 130) * 0.12;
        particleContext.beginPath();
        particleContext.moveTo(first.x, first.y);
        particleContext.lineTo(second.x, second.y);
        particleContext.strokeStyle =
          `rgba(167,139,250,${alpha})`;
        particleContext.lineWidth = 0.8;
        particleContext.stroke();
      }
    }
  }

  particles.forEach((particle) => {
    particleContext.beginPath();
    particleContext.arc(
      particle.x,
      particle.y,
      particle.radius,
      0,
      Math.PI * 2,
    );
    particleContext.fillStyle = `${particle.color}0.5)`;
    particleContext.fill();

    particle.x += particle.vx;
    particle.y += particle.vy;
    if (particle.x < 0) particle.x = canvas.width;
    if (particle.x > canvas.width) particle.x = 0;
    if (particle.y < 0) particle.y = canvas.height;
    if (particle.y > canvas.height) particle.y = 0;
  });
}

function animateParticles() {
  drawParticleBackground();
  requestAnimationFrame(animateParticles);
}

animateParticles();

(async function boot() {
  await checkConnection();
  if (state.connected) {
    const data = await apiFetch('/state');
    if (data && data.board) {
      state.humanPlayer = 1;
      renderBoard(data);
    } else {
      await resetGame();
    }
  }
  setInterval(checkConnection, 10000);
})();
