"""Member 3 - Double DQN with action masking and decomposed Q-heads.

Import from the submodules (keeps torch out of the import path of non-DQN code):
    from src.agents.dqn.agent import DoubleDQNAgent
    from src.agents.dqn.policy import DQNPolicy
"""
HEAD_NAMES = ("mastery_gain", "challenge_fit", "time_cost")


def reward_vector(info: dict):
    """Split the env's weighted reward components into the 3 Q-head targets.

    The three entries sum EXACTLY to the env reward, so sum_h Q_h = Q_total.
        mastery_gain  = alpha*dmastery + beta*bonus
        challenge_fit = -delta*challenge_violation - eta*prereq_violation
        time_cost     = -lambda*time
    """
    w = info["weighted_components"]
    return (w["mastery_gain"] + w["mastery_bonus"],
            w["challenge_penalty"] + w["prereq_penalty"],
            w["time_cost"])
