"""Multi-view course policy with action chunking."""

from collections import deque

import numpy as np


class Policy:
    action_mode = "joint_position"
    requires_cameras = True

    def __init__(self, pipe, name, history, cameras, prompt):
        self.pipe, self.name, self.history, self.cams, self.prompt = (
            pipe,
            name,
            history,
            cameras,
            prompt,
        )

    def reset(self, context):
        self.actions = deque()
        self.frames = deque(maxlen=self.history)
        self.states = deque(maxlen=self.history)
        self.seed = context.seed
        self.hold = None
        self.step = 0

    def act(self, observation, task):
        assert task == self.prompt
        state = np.asarray(observation["observation.state"])
        assert state.shape == (16,)
        if self.hold is None:
            self.hold = state[8:].copy()
        # Keep the last two *control frames*, not the last two planning calls.
        if len(self.actions) < self.history:
            self.frames.append(np.stack([observation[k] for k in self.cams]))
            self.states.append(state[:8].astype("float32"))
        if not self.actions:
            while len(self.frames) < self.history:
                self.frames.appendleft(self.frames[0])
                self.states.appendleft(self.states[0])
            self.pipe.send((self.seed, self.step, np.stack(self.frames), np.stack(self.states)))
            self.actions.extend(self.pipe.recv())
        self.step += 1
        if self.step % 1000 == 0:
            print("steps", self.name, self.seed, self.step, flush=True)
        return np.concatenate((self.actions.popleft(), self.hold))
