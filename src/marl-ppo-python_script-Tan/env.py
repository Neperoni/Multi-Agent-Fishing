"""
Patrol vs. illegal fishing grid game.

Patrol boats try to catch fishing boats on an 8x8 grid. A few cells are
fishing spots. Fishers get points for sitting on a fishing spot, and lose
points if a patrol catches them. Patrols get points for catches and lose a
little each turn a fisher is fishing.

Everyone moves at the same time. The setup is similar to PettingZoo's
parallel environments: you pass in a dict of moves (one per boat) and get
back dicts of observations, rewards and done flags, also one per boat.

Moves: 0 stay, 1 up, 2 down, 3 left, 4 right.
"""
import numpy as np

# How each move changes (row, col)
MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


class FishingPatrolEnv:
    n_actions = 5

    def __init__(self, grid_size=8, n_patrols=2, n_fishers=3, max_steps=50,
                 catch_radius=0, hotspots=None):
        self.G = grid_size
        self.max_steps = max_steps
        # 0 means a patrol has to land on the same cell as the fisher to catch it
        self.catch_radius = catch_radius
        self.patrols = [f"patrol_{i}" for i in range(n_patrols)]
        self.fishers = [f"fisher_{i}" for i in range(n_fishers)]
        self.possible_agents = self.patrols + self.fishers
        # Fishing spots as (row, col). They stay in the same place every game.
        g = grid_size
        self.hotspots = np.array(hotspots if hotspots is not None else
                                 [[1, 1], [1, g - 2], [g // 2 - 1, g // 2]])
        self.rng = np.random.default_rng()

    @property
    def obs_dim(self):
        # How many numbers each boat sees:
        # my position (2), then row, col and still-playing flag for every
        # other boat (3 each), then row and col of each fishing spot (2 each),
        # then time left (1)
        n = len(self.possible_agents)
        return 2 + 3 * (n - 1) + 2 * len(self.hotspots) + 1

    @property
    def state_dim(self):
        # The full board for the critic: position and still-playing flag
        # for every boat, plus how far into the game we are
        return 3 * len(self.possible_agents) + 1

    def reset(self, seed=None):
        """Start a new game and return what each boat sees."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.pos, self.alive = {}, {}
        for a in self.patrols:               # patrols start on the bottom row
            self.pos[a] = np.array([self.G - 1, self.rng.integers(self.G)])
            self.alive[a] = True
        for a in self.fishers:               # fishers start somewhere in the top half
            self.pos[a] = np.array([self.rng.integers(self.G // 2),
                                    self.rng.integers(self.G)])
            self.alive[a] = True
        self.agents = list(self.possible_agents)   # boats still in the game
        return self._all_obs(), {a: {} for a in self.possible_agents}

    def step(self, actions):
        """Play one turn. actions is a dict like {"patrol_0": 2, "fisher_1": 0, ...}."""
        self.t += 1
        rewards = {a: 0.0 for a in self.possible_agents}
        terminations = {a: False for a in self.possible_agents}

        # Move every boat that's still in the game. np.clip keeps them on the board.
        for a in self.agents:
            self.pos[a] = np.clip(self.pos[a] + MOVES[actions[a]], 0, self.G - 1)

        # Check for catches
        caught = []
        for f in [a for a in self.agents if a in self.fishers]:
            for p in self.patrols:
                if np.abs(self.pos[f] - self.pos[p]).max() <= self.catch_radius:
                    caught.append(f)
                    break
        for f in caught:
            rewards[f] -= 10.0
            terminations[f] = True
            self.alive[f] = False
            # Both patrols get the +10, not just the one that made the catch.
            # That way they're rewarded for working together.
            for p in self.patrols:
                rewards[p] += 10.0

        # Fishers that are still free and sitting on a fishing spot earn +1.
        # Patrols lose 0.2 for each one, so they also care about stopping fishing.
        fishing = 0
        for f in self.fishers:
            if self.alive[f] and self._on_hotspot(self.pos[f]):
                rewards[f] += 1.0
                fishing += 1
        for p in self.patrols:
            rewards[p] -= 0.2 * fishing

        self.agents = [a for a in self.agents if self.alive[a]]

        # The game ends when every fisher is caught or time runs out.
        # terminations = the game really ended for that boat
        # truncations  = we hit the turn limit
        all_caught = not any(self.alive[f] for f in self.fishers)
        if all_caught:
            for a in self.possible_agents:
                terminations[a] = True
        timeout = self.t >= self.max_steps and not all_caught
        truncations = {a: timeout for a in self.possible_agents}
        if all_caught or timeout:
            self.agents = []

        # Extra numbers we use for logging, not for learning
        infos = {a: {"caught": len(caught), "fishing": fishing} for a in self.possible_agents}
        return self._all_obs(), rewards, terminations, truncations, infos

    def observe(self, agent):
        """What one boat sees. Everything is measured from that boat's own position."""
        # Divide by the grid size so the numbers stay between -1 and 1
        scale = self.G - 1
        me = self.pos[agent]
        feats = [me / scale]
        for other in self.possible_agents:
            if other == agent:
                continue
            # If the other boat is out of the game, just send zeros
            rel = (self.pos[other] - me) / scale if self.alive[other] else np.zeros(2)
            feats.append(np.append(rel, float(self.alive[other])))
        for h in self.hotspots:
            feats.append((h - me) / scale)
        feats.append([1 - self.t / self.max_steps])    # time left
        return np.concatenate(feats).astype(np.float32)

    def state(self):
        """The whole board. Only the critic uses this during training, the boats never see it."""
        scale = self.G - 1
        feats = []
        for a in self.possible_agents:
            feats.append(np.append(self.pos[a] / scale, float(self.alive[a])))
        feats.append([self.t / self.max_steps])        # how far into the game we are
        return np.concatenate(feats).astype(np.float32)

    def _all_obs(self):
        return {a: self.observe(a) for a in self.possible_agents}

    def _on_hotspot(self, p):
        return bool((self.hotspots == p).all(axis=1).any())

    def render(self):
        """Print the board. P = patrol, F = fisher, ~ = fishing spot, * = two boats on one cell."""
        grid = [["." for _ in range(self.G)] for _ in range(self.G)]
        for r, c in self.hotspots:
            grid[r][c] = "~"
        for i, f in enumerate(self.fishers):
            if self.alive[f]:
                r, c = self.pos[f]
                grid[r][c] = "F" if grid[r][c] in ".~" else "*"
        for p in self.patrols:
            r, c = self.pos[p]
            grid[r][c] = "P" if grid[r][c] in ".~" else "*"
        print(f"t={self.t}")
        print("\n".join(" ".join(row) for row in grid))
        print()
