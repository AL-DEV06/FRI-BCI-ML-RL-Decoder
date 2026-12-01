"""Open the RUKA-v2 pose controller in MuJoCo's passive viewer."""

import argparse
import time

import mujoco.viewer

from .commands import Command, load_decoder_trials
from .env import RukaPoseEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-xml", default="third_party/ruka_v2/scene.xml")
    parser.add_argument("--policy")
    parser.add_argument("--predictions", help="Display saved decoder trials as separate simulation episodes.")
    args = parser.parse_args()
    policy = None
    if args.policy:
        from stable_baselines3 import PPO
        policy = PPO.load(args.policy, device="cpu")
    env = RukaPoseEnv(args.model_xml)
    try:
        trials = load_decoder_trials(args.predictions) if args.predictions else None
        sequence = [Command.OPEN, Command.HOLD, Command.CLOSE, Command.HOLD]
        first = trials[0].command if trials else Command.OPEN
        observation, _ = env.reset(options={"command": first})
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            counter = 0
            while viewer.is_running():
                start = time.monotonic()
                if trials and counter and counter % env.horizon == 0:
                    trial = trials[(counter // env.horizon) % len(trials)]
                    observation, _ = env.reset(seed=10000 + counter // env.horizon, options={"command": trial.command})
                elif not trials and counter and counter % 150 == 0:
                    env.set_command(sequence[(counter // 150) % len(sequence)])
                    observation = env._observation()
                action = env.scripted_action() if policy is None else policy.predict(observation, deterministic=True)[0]
                observation, _, _, _, _ = env.step(action)
                viewer.sync()
                time.sleep(max(0, env.control_seconds - (time.monotonic() - start)))
                counter += 1
    finally:
        env.close()


if __name__ == "__main__":
    main()
