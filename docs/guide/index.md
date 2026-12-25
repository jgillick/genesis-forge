# How It Works

When you ran the [Quick Start](quick_start.md), a lot happened that you didn't have to write. Let's look at what's going on while your robot trains, and where each piece of your environment fits in.

If you've trained RL agents before, most of this will be familiar. Skip to [The training loop](#the-training-loop) to see how the managers map onto it. If you've used Isaac Lab, see [Coming from Isaac Lab](isaac_lab.md).

## You write the score, not the behavior

If you've programmed a robot before, you probably wrote the behavior yourself: read a sensor, check a threshold, move a motor. That works well until the behavior gets complicated. Nobody wants to write the rules for how twelve leg joints should move, 50 times a second, to keep a robot dog walking.

With reinforcement learning (RL), you don't write the behavior. You write a score for how well the robot is doing, and a training algorithm tries millions of things in a simulator to find the behavior that scores the highest. Much like training a dog with treats, you reward what you want and the robot works out how to do it.

This is also where the comparison to regular programming ends. You can't step through the result in a debugger, and the robot will do exactly what your score rewards, which isn't always what you meant. Most of your time in RL goes into adjusting the score and watching what the robot does with it.

### Reward the goal, not the motion

When you're used to writing the behavior, it's tempting to write rewards that describe it: lift this leg, then that one, keep the knees at this angle. This usually works against you. The robot can only be as good as the motion you described, and you've taken on the hard part of the problem yourself.

It works better to reward the outcome you want, and let the robot find the motion. The Go2 environment doesn't have a single reward about how the legs should move. It rewards moving forward at the target speed and holding the body at a certain height, and it penalizes bouncing and jittery motors. The walking gait comes out of that on its own. [Designing Rewards](rewards.md) shows what happens when you try it the other way.

## The three parts

| Part | What it is | Who provides it |
| ---- | ---------- | --------------- |
| **Environment** | The simulated robot and its world, plus your definition of the task: what the robot senses, what it controls, and how it's scored | You, with Genesis Forge |
| **Policy** | A small neural network that turns sensor values into motor commands. This is the thing you're training, and the only part that ends up on your real robot. | Created by the training library |
| **Training algorithm** | Runs the policy in the environment, looks at the scores, and adjusts the policy to score higher next time | A training library, like [RSL-RL](https://github.com/leggedrobotics/rsl_rl) or [skrl](https://skrl.readthedocs.io/en/latest/) |

Genesis Forge is the environment part. The physics come from the [Genesis Simulator](https://genesis-world.readthedocs.io/en/latest/), and Genesis Forge gives you the managers to define the task on top of it.

## The training loop

Training is one loop, repeated millions of times. The policy looks at the robot's sensors and picks an action, the simulator moves forward a fraction of a second, and the environment reports back how that went. That's one **step**. The Go2 example takes 50 steps per simulated second.

<div class="gf-diagram-wrap">
--8<-- "docs/media/diagrams/policy_environment.svg"
</div>

Here's what happens inside each step, and the manager that handles it:

<div class="gf-diagram-wrap">
--8<-- "docs/media/diagrams/training_step.svg"
</div>

1. **The policy sends a list of actions.** For the Go2, that's 12 numbers, one for each leg joint.
2. **The actions become motor commands.** The [action manager](managers/action.md) scales each number and turns it into a target position for a joint. The [actuator manager](managers/actuator.md) controls how those joint motors move, like how stiff they are.
3. **The simulator moves forward.** Genesis works out the physics for this slice of time: the motors push, the feet hit the ground, the body moves.
4. **Should the episode end?** The [termination manager](managers/termination.md) checks whether the robot fell over, or ran out of time. Robots that are done get put back at the start by the [event manager](managers/event.md).
5. **How did it go?** The [reward manager](managers/reward.md) runs each of your reward functions, multiplies each by its weight, and adds them up into one number.
6. **The robot senses the world.** The [observation manager](managers/observation.md) collects the values the policy can see. For the Go2 that's 45 numbers: body velocity, the direction of gravity, joint positions and speeds, and its last actions.

The observations and the reward go back to the training library, the policy picks its next actions, and the loop starts again.

You can add other managers that hook into parts of this loop. For example, an [event manager](managers/event.md) might shove your robot at random intervals, a [command manager](managers/command.md) can give it a new direction to walk in, and a [curriculum manager](curriculum.md) can make the task harder as it gets better.

You don't write this loop. `ManagedEnvironment` runs it for you, and your job is to configure the managers.

## Episodes

An **episode** is one attempt at the task, from a reset until the robot fails or time runs out. In the Go2 example, an episode ends when the robot tips over too far, or after 20 seconds.

Those two endings mean different things, and the training algorithm treats them differently. Falling over is a failure the robot should learn to avoid. Running out of time isn't, since the robot was doing fine and you just stopped the clock. This is why the timeout has `"time_out": True` in the termination config.

## Thousands of robots at once

One robot learning by trial and error would take a very long time. So the simulator runs thousands of copies of your environment side by side, and each one is trying something slightly different.

<video autoplay="" muted="" loop="" playsinline="" controls="" src="../media/cmd_locomotion.webm"></video>

The Quick Start trains 4096 robots. The training library collects 24 steps from every robot, and then updates the policy with what it learned. That's one training **iteration**:

```
4096 robots x 24 steps = 98,304 steps per iteration
98,304 steps x 155 iterations = 15,237,120 steps
```

At 50 steps per second, that's about 85 hours of walking practice, and it probably only took a few minutes on your computer.

This is also why everything in your environment is a [tensor](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) (PyTorch's version of an array) with one row per robot. A reward function doesn't return one number, it returns 4096 of them:

```python
def my_reward(env: GenesisEnv) -> torch.Tensor:
    ...  # <~ returns a tensor with the shape (num_envs,)
```

## Glossary

| Term | What it means |
| ---- | ------------- |
| **Policy** | The neural network you're training. Sensor values go in, motor commands come out. |
| **Observation** | What the policy can sense on each step. On a real robot, these are your sensor readings. |
| **Action** | What the policy outputs on each step. These are scaled and turned into motor commands. |
| **Reward** | The score for one step. You define it as a list of functions, each with a weight. |
| **Step** | One pass through the training loop. The Go2 example runs at 50 steps per second. |
| **Episode** | One attempt at the task, from a reset until the robot fails or time runs out. |
| **Termination** | A condition that ends an episode, like falling over. |
| **Iteration** | One round of training: collect steps from every robot, then update the policy. |
| **Command** | An instruction the robot should follow, like "walk forward at 0.5 m/s". It's part of the observation, and the reward scores how well the robot follows it. |
| **Curriculum** | Making the task harder as the robot gets better, like moving it to rougher terrain. |
| **Domain randomization** | Adding noise and variation to the simulation, so the policy doesn't depend on details that will be different on your real robot. |
| **Sim-to-real** | Moving a policy from the simulator to a real robot. See [Sim to Real](sim_to_real.md) and [Deploy to Robot](deployment.md). |
| **PPO** | The training algorithm most robot locomotion work uses, and the one in the examples. You don't need to understand it to get started. |

## What carries over

These ideas aren't specific to Genesis Forge. Observations, actions, rewards, terminations, curriculums, and domain randomization work the same way in every RL robotics framework. What Genesis Forge adds is the managers that organize them, and the tools to move the result onto a real robot.

## Next steps

- See how [managers](environment.md) are configured, and [which ones to start with](managers/index.md#where-to-start)
- Work through the [Examples](examples.md), one at a time
- Learn how to choose and tune rewards in [Designing Rewards](rewards.md)
