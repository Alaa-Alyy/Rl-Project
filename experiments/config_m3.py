# final Double DQN settings
FINAL = dict(
    steps=200_000, lr=1e-4, batch=256, demo_episodes=300,
    eps_start=0.3, eps_fraction=0.5, tau=0.005, n_step=3,
    buffer=300_000, clip=1.0, hidden=[256, 256],
)