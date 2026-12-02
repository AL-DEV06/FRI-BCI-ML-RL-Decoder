"""Open the RUKA-v2 pose controller in MuJoCo's passive viewer."""

import argparse
import math
import time
from pathlib import Path

from .commands import Command, load_decoder_trials
from .env import RukaPoseEnv
from .eeg_replay import SignalReplay


def pace_frame(start, control_seconds, speed):
    """Pace wall time without changing the physics or EEG sample clock."""
    time.sleep(max(0, control_seconds / speed - (time.monotonic() - start)))


def run_eeg_replay(env, replay, policy=None, viewer=None, monitor=None, seconds=None, realtime=True, speed=.75):
    """Reset at episode boundaries and release commands only after signal arrival."""
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be finite and positive.")
    observation, _ = env.reset(seed=10000, options={"command": Command.HOLD})
    counter, trial, transitions = 0, 0, []
    episode_start = 0
    while seconds is None or counter * env.control_seconds < seconds:
        start = time.monotonic()
        if viewer is not None and not viewer.is_running():
            break
        if monitor is not None and (monitor.stop.is_set() or not monitor.process.is_alive()):
            break
        elapsed = (counter - episode_start) * env.control_seconds
        if elapsed >= replay.duration - 1e-8:
            trial = (trial + 1) % len(replay.samples)
            if not replay.metadata.get("continuous"):
                observation, _ = env.reset(seed=10000 + counter, options={"command": Command.HOLD})
            episode_start = counter
            elapsed = 0.
        command = replay.command_at(trial, elapsed)
        if command != env.command:
            env.set_command(command)
            observation = env._observation()
            transitions.append({"trial": trial, "seconds": elapsed, "command": command.name})
        action = env.scripted_action() if policy is None else policy.predict(observation, deterministic=True)[0]
        observation, _, _, _, info = env.step(action)
        if monitor is not None and counter % 5 == 0:
            monitor.publish(trial, elapsed + env.control_seconds, env.command, info["normalized_pose_error"])
        if viewer is not None:
            viewer.sync()
        if realtime:
            pace_frame(start, env.control_seconds, speed)
        counter += 1
    return {"steps": counter, "transitions": transitions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-xml", default="third_party/ruka_v2/scene.xml")
    parser.add_argument("--policy")
    parser.add_argument("--predictions", help="Display saved decoder trials as separate simulation episodes.")
    parser.add_argument("--eeg-replay", help="Open a separate EEG window synchronized to this prepared signal bundle.")
    parser.add_argument("--seconds", type=float, help="Stop after this many simulation seconds.")
    parser.add_argument("--speed", type=float, default=.75, help="Playback speed relative to real time (default: 0.75). Headless checks are unthrottled.")
    parser.add_argument("--headless", action="store_true", help="Check replay and physics without opening windows.")
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive.")
    if args.eeg_replay and args.predictions:
        parser.error("The EEG bundle already includes matched commands; choose --eeg-replay or --predictions.")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive.")
    if args.headless and (not args.eeg_replay or args.seconds is None):
        parser.error("--headless requires --eeg-replay and a finite --seconds limit.")
    replay = SignalReplay.load(args.eeg_replay) if args.eeg_replay else None
    policy = None
    if args.policy:
        from stable_baselines3 import PPO
        policy = PPO.load(args.policy, device="cpu")
    env = RukaPoseEnv(args.model_xml, episode_seconds=replay.duration if replay else 4.)
    monitor = None
    try:
        if replay:
            if args.headless:
                print(run_eeg_replay(env, replay, policy, seconds=args.seconds, realtime=False))
                return
            from .eeg_monitor import EEGMonitor
            import mujoco.viewer
            monitor = EEGMonitor(Path(args.eeg_replay))
            monitor.start()
            env.reset(options={"command": Command.HOLD})
            with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
                result = run_eeg_replay(env, replay, policy, viewer, monitor, args.seconds, speed=args.speed)
            if monitor.process.exitcode not in (None, 0):
                raise RuntimeError("The EEG window failed. Check its error above and install requirements-mujoco-eeg.txt.")
            if args.seconds is not None:
                print(result)
            return
        import mujoco.viewer
        trials = load_decoder_trials(args.predictions) if args.predictions else None
        sequence = [Command.OPEN, Command.HOLD, Command.CLOSE, Command.HOLD]
        first = trials[0].command if trials else Command.OPEN
        observation, _ = env.reset(options={"command": first})
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            counter = 0
            while viewer.is_running():
                if args.seconds is not None and counter * env.control_seconds >= args.seconds:
                    break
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
                pace_frame(start, env.control_seconds, args.speed)
                counter += 1
    finally:
        if monitor is not None:
            monitor.close()
        env.close()


if __name__ == "__main__":
    main()
