# Genesis Forge Examples

The best way to learn Genesis Forge is to work through these examples. Each one builds on the one before it and adds one new idea, so you never have to take in a whole environment at once.

Every example has a README that explains what's new, and they all run the same way:

```bash
cd examples/basic
uv run ./train.py
uv run ./eval.py
```

## Start here: a walking robot

Work through these in order. They all use the Go2 robot dog.

| | Example | What you'll learn |
| --- | --- | --- |
| <a href="./basic/"><img src="../docs/media/examples/basic.gif" width="200" alt="Basic locomotion"></a> | **1. [Basic locomotion](./basic/)** | Teach the Go2 to walk forward. This is the one from the [Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html). |
| <a href="./command_direction/"><img src="../docs/media/examples/command_direction.gif" width="200" alt="Command direction"></a> | **2. [Command direction](./command_direction/)** | Tell the robot which way to walk, and drive it with a gamepad. |
| <a href="./contacts/"><img src="../docs/media/examples/contacts.gif" width="200" alt="Contacts"></a> | **3. [Contacts](./contacts/)** | Track foot contacts, and reward the robot for taking longer steps. |
| <a href="./domain_randomization/"><img src="../docs/media/examples/domain_randomization.gif" width="200" alt="Domain randomization"></a> | **4. [Domain randomization](./domain_randomization/)** | Add noise and random pushes, so the policy is robust enough for a real robot. |
| <a href="./rough_terrain/"><img src="../docs/media/examples/rough_terrain.gif" width="200" alt="Rough terrain"></a> | **5. [Rough terrain](./rough_terrain/)** | Walk on uneven ground. |
| <a href="./terrain_curriculum/"><img src="../docs/media/examples/terrain_curriculum.gif" width="200" alt="Terrain curriculum"></a> | **6. [Terrain curriculum](./terrain_curriculum/)** | Start on flat ground, and move each robot to rougher terrain as it improves. |
| <a href="./gait_trainer/"><img src="../docs/media/examples/gait_trainer.gif" width="200" alt="Gait trainer"></a> | **7. [Gait trainer](./gait_trainer/)** | Teach different gaits with a custom command manager. This one is more advanced. |

## Wheeled robots, and onto real hardware

These examples train robots you can build, and the first one goes all the way to a real robot.

| | Example | What you'll learn |
| --- | --- | --- |
| <a href="./wheeled_robot/"><img src="../docs/media/examples/wheeled_robot.gif" width="200" alt="Wheeled robot"></a> | **1. [Wheeled robot](./wheeled_robot/)** | Drive a four-wheeled car in a commanded direction, then deploy the policy to the real car on a Raspberry Pi. |
| <a href="./wheeled_robot_navigation/"><img src="../docs/media/examples/wheeled_robot_navigation.gif" width="200" alt="Navigation"></a> | **2. [Navigation](./wheeled_robot_navigation/)** | Drive to a goal pose while avoiding obstacles, using a range sensor. |
| <a href="./wheeled_balance/"><img src="../docs/media/examples/wheeled_balance.gif" width="200" alt="Two-wheeled balance"></a> | **3. [Two-wheeled balance](./wheeled_balance/)** | Balance [Puck](https://github.com/t413/Puck), an open-source robot, on two wheels with torque control. |

## Advanced examples

These stand on their own, so try them in any order.

| | Example | What you'll learn |
| --- | --- | --- |
| <a href="./multi_agent_rl/"><img src="../docs/media/examples/multi_agent_rl.svg" width="200" alt="Multi-agent RL"></a> | **[Multi-agent RL](./multi_agent_rl/)** | One agent for each leg, learning to walk together. |
| <a href="./berkeley_humanoid/"><img src="../docs/media/examples/berkeley_humanoid.gif" width="200" alt="Humanoid locomotion"></a> | **[Humanoid locomotion](./berkeley_humanoid/)** | Teach the Berkeley Humanoid robot to walk. |
| <a href="./stand_up/"><img src="../docs/media/examples/stand_up.gif" width="200" alt="Stand up"></a> | **[Stand up](./stand_up/)** | The Go2 learns to stand up from the ground. |

## Learn more

The [documentation](https://docs.genesisforge.io/en/latest/guide/examples.html) has a guide page for each manager these examples use.
