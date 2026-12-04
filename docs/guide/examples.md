# 🤖 Examples

The best way to learn Genesis Forge is to work through the [examples](https://github.com/jgillick/genesis-forge/tree/main/examples). Each one builds on the one before it and adds one new idea, so you never have to take in a whole environment at once.

Every example has a README that explains what's new, and they all run the same way:

```bash
cd genesis-forge/examples/basic
uv run ./train.py
uv run ./eval.py
```

## Start here: a walking robot

Work through these in order. They all use the Go2 robot dog.

| Example | What you'll learn | Read along with |
| ------- | ----------------- | --------------- |
| 1. [Basic locomotion](https://github.com/jgillick/genesis-forge/tree/main/examples/basic) | Teach the robot to walk forward. This is the one from the [Quick Start](quick_start.md). | [Reward](managers/reward.md), [Observation](managers/observation.md) |
| 2. [Command direction](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction) | Tell the robot which way to walk, and drive it with a gamepad | [Command](managers/command.md), [Gamepad](gamepad.md) |
| 3. [Contacts](https://github.com/jgillick/genesis-forge/tree/main/examples/contacts) | Track foot contacts, and reward the robot for taking longer steps | [Contact](managers/contact.md) |
| 4. [Domain randomization](https://github.com/jgillick/genesis-forge/tree/main/examples/domain_randomization) | Add noise to the environment, so the policy is robust enough for a real robot | [Event](managers/event.md), [Actuator](managers/actuator.md) |
| 5. [Rough terrain](https://github.com/jgillick/genesis-forge/tree/main/examples/rough_terrain) | Walk on uneven ground | [Terrain](managers/terrain.md) |
| 6. [Terrain curriculum](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) | Start on flat ground, and move each robot to rougher terrain as it improves | [Terrain](managers/terrain.md) |
| 7. [Gait trainer](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) | Teach different gaits with a custom command manager. This one is more advanced. | [Command](managers/command.md) |

## Wheeled robots, and onto real hardware

These examples train robots you can build, and the first one goes all the way to a real robot.

| Example | What you'll learn | Read along with |
| ------- | ----------------- | --------------- |
| 1. [Wheeled robot](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) | Drive a four-wheeled car in a commanded direction, then deploy the policy to the real car on a Raspberry Pi | [Action](managers/action.md), [Deploy to Robot](deployment.md) |
| 2. [Navigation](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot_navigation) | Drive to a goal pose while avoiding obstacles, using a range sensor | [Command](managers/command.md), [Contact](managers/contact.md) |
| 3. [Two-wheeled balance](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance) | Balance [Puck](https://github.com/t413/Puck), an open-source robot, on two wheels with torque control | [Action](managers/action.md), [Command](managers/command.md), [Event](managers/event.md) |

## Advanced examples

- [Multi-agent RL](https://github.com/jgillick/genesis-forge/tree/main/examples/multi_agent_rl) - one agent per leg, learning to walk together
- [Humanoid locomotion](https://github.com/jgillick/genesis-forge/tree/main/examples/berkeley_humanoid) - the Berkeley Humanoid robot
- [Stand up](https://github.com/jgillick/genesis-forge/tree/main/examples/stand_up) - the Go2 learns to stand up from the ground

## Next steps

- Read [How It Works](index.md) to see what happens in each training step
- Learn how [managers](environment.md) are configured
- Look up the details of each [manager](managers/index.md)
