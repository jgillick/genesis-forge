# Managers

Each manager handles one part of your training program: rewards, observations, actions, and so on. You set them up in your environment's `config()` method, and `ManagedEnvironment` calls them at the right time. [Building an Environment](../environment.md) shows how an environment is put together.

## Manager lifecycle

All managers follow the same lifecycle:

1. **Build**: Called once, before the first step, to set up the manager and its buffers
2. **Step**: Called on every environment step
3. **Reset**: Called when an episode ends, for the environments that are resetting

[The training loop](../index.md#the-training-loop) shows the order the managers run in on each step.

## Where to start

You don't need every manager to train a robot. Start with the basics, and add the others when your robot needs them.

**The basics.** Nearly every environment uses these:

- [Event](event.md) - Reset and randomize your robot, and push it around
- [Actuator](actuator.md) - Configure your robot's joints
- [Action](action.md) - Turn the policy's output into joint commands
- [Observation](observation.md) - Define what the policy can sense
- [Reward](reward.md) - Tell the robot what you want it to do
- [Termination](termination.md) - Decide when an episode ends

**Commands and sensing.** Add these to direct your robot and sense the world around it:

- [Command](command.md) - Give your robot a velocity, a goal, or a pose to follow
- [Contact](contact.md) - Detect foot steps and collisions
- [Terrain](terrain.md) - Train on rough ground

**Training progress.** Add this when the full task is too hard to learn from the start:

- [Curriculum](../curriculum.md) - Make the task harder as your robot gets better

**Robustness and logging.** Add these to get ready for a real robot:

- [Monitor](monitor.md) - Log values like motor power and torque
