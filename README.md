# Grenight

A zero-knowledge reinforcement learning agent that plays a small chess variant (5×4 board, 16 pieces), built end to end: the game engine, the environment, the action/state encoding, the agent and the evaluation pipeline.

The project was made for the course *Agent-Based Systems*. The goal was to see how far a purely value-based agent (Double Deep Q Network with a convolutional network, no tree search, no hand-crafted knowledge beyond the rules) can get on a game as complex as chess, and what each design decision actually buys.

## Why this project is more than "train DQN on a Gym env"

No ready-made environment was used. Nothing in the course required it, but off-the-shelf chess environments do not support a custom board size, so the whole stack was written from scratch:

- **Own rules engine.** Move generation per piece, check and checkmate detection, pawn promotion, and every draw rule (stalemate, insufficient material, threefold repetition, 50 moves without progress).
- **Own environment** with a Gym-style interface (`reset`, `step`, legal-action mask, random legal action sampling).
- **Own state and action encoders**, designed after AlphaZero but adapted to a 5×4 board.
- **Own training loop**, opponent pool, prioritized replay buffer and evaluation tooling.

This makes the board size, piece set, reward structure and starting positions fully controllable, which is what made the experiments below possible.

## System design

The code is split into layers, so that the game rules know nothing about learning, and the agent knows nothing about how moves are generated.

```
domain/        board, pieces, requests, exceptions, configs (pure game logic)
application/   game service: make_move, valid-move gathering, board getters
environment/   GrenightEnvironment, ActionEncoder, PiecePlaneEncoder,
               curriculum scenarios
agent/         GrenightAgent, Network, OpponentPool, evaluation
```

### Environment
- 5×4 board, 16 pieces at the start. Episodes are capped at 200 half-moves.
- The environment owns the draw rules and the reward, so the agent only sees `(state, reward, done, info)`.
- Legal actions are computed once per position and cached. The mask is used both when selecting actions and when computing the target value.

### State representation
A 10-plane tensor of size 5×4: eight binary piece planes (4 piece types × 2 colours), one plane for the number of moves without progress (normalised by 50) and one for the repetition count (normalised by 3). The absolute-perspective version adds one "side to move" plane.

The **canonical** version (as in AlphaZero) rotates the board so the network always sees the side to move as white. This halves the state space and removes the need for the extra plane. It also makes it possible for one network to play both colours.

### Action space
An action is a (from-square, to-square) pair, giving 20 × 20 = 400 indices, plus extra indices for promotion to rook or queen: 420 actions in the canonical version, 440 in the absolute one. Illegal actions are masked out of `argmax`, ε-greedy and the target computation.

### Network
Convolutional: 3×3 conv (64 channels), GroupNorm, SiLU, then 6 residual blocks (or 2 plain conv units in the non-residual variant), a 256-unit fully connected layer with LayerNorm, and a 128-unit layer that outputs one Q-value per action. The dueling variant splits the head into `V(s)` and `A(s,a)`, with the mean advantage taken over legal actions only.

### Learning
- Double Deep Q Network with a hard target-network update.
- Prioritized Experience Replay (α = 0.6, β annealed from 0.4 to 1), implemented as a circular buffer instead of a sum-tree.
- Huber loss, Adam, gradient clipping, ε-greedy exploration with linear decay.

### Target value
- **Against a random opponent**, the opponent's reply is treated as part of the environment: one transition is the agent's move plus the random reply, and the target is discounted by γ².
- **In self-play**, every half-move is a transition and the target is negamax: `y = r − γ·Q_target(s', a*)`.

### Self-play with an opponent pool
The agent plays either colour at random. Once snapshots exist, in 50% of episodes the opponent is a random snapshot from a pool of up to 5 earlier policies (playing greedily), and in the other 50% it is the agent itself. Snapshots are taken less often as training advances (every 500, 1000, then 2000 episodes). This keeps the agent from overfitting to a single opponent.

### Reward shaping (optional)
Draw penalties (stalemate and 50-move rule −1, insufficient material −0.5, threefold repetition −0.5 or 0 when repetition favours the agent) plus a potential-based term `γ·Φ(s') − Φ(s)` with `Φ` as material balance. The draw penalties are not potential-based, so the policy-invariance guarantee does not hold for them.

### Rook curriculum
Rooks start blocked in the initial position and were rarely developed. In 10% of episodes, training starts from a random endgame position (two kings, up to 2 rooks, pawns, random side to move, guaranteed to have legal moves), which makes rook play much more frequent.

## Frontend

The project also includes a graphical frontend for playing the game directly. It supports two modes:

- **Two players:** two humans play against each other on the same board, using the same rules engine as the training environment, so every move, check, checkmate and draw rule behaves exactly as it did during training.
- **Human vs. agent:** a human plays against the best-performing agent implementation from the experiments below, using its trained weights. The agent picks the highest-valued legal action, with no exploration.

<img src="src/API%26Environment%26Agent/agent/analytics/rook_scenario.png" width="50%" alt="Rook scenario">

## Experiments

13 implementations, named `SXYYYYY(R(E))`, where each digit is a flag for: self-play, Double, Dueling, Residual, Canonical, Reward Shaping. `R` marks the refactored version and `E` the version with the same episode count and ε decay as the earlier ones.

Because two random players draw 64–68% of games, the main metric is the **decisive win rate**: wins / (wins + losses), ignoring draws.

Main findings:

| Question | Result |
|---|---|
| Double DQN vs DQN | Q-values of plain DQN diverge; final win rate vs random 79.0% (Double) vs 17.5% (plain) |
| Does a good result vs random transfer to stronger opponents? | No, which motivated self-play |
| Canonical vs absolute perspective | Canonical: 4.7% fewer draws and better results as black |
| Dueling Network | Best decisive win rate (64.2%); kept despite a larger white bias |
| Reward Shaping (current form) | Worse: 31.7% alone, 49.2% with Dueling |
| Rook curriculum | Clearly improves rook play |

## Limitations

- Every configuration was trained with a single seed, and 100 games per pairing gives roughly ±10 percentage points of uncertainty.
- Tested on a small board only, so the white-side bias is not yet confirmed on a larger one.
- The agent is purely value-based and uses no search. The main conclusion is that, without an extra system such as AlphaZero's tree search and a realistic number of training episodes, a zero-knowledge network is not enough for a competitive chess agent.

## Next steps

- Scale the board to check the white-side bias.
- Rework the reward shaping values.
- Multiple seeds with proper statistics.
- Add search (e.g. Monte Carlo tree search) on top of the value network.

## Running

Training is started through `train_agent(...)`, with flags for self-play, double net, dueling net, residual net, canonical representation and reward shaping:

```python
train_agent(
    is_self_play=True,
    is_double_net=True,
    is_dueling_net=True,
    is_residual_net=True,
    is_canonical_version=True,
    will_do_reward_shaping=False,
)
```

Checkpoints are saved periodically. Detailed analysis of Q-values and results is in the notebook `verS0.ipynb` and `verS1.ipynb`.
