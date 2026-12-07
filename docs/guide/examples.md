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

<div class="gf-examples" markdown>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/basic.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">1</span> **[Basic locomotion](https://github.com/jgillick/genesis-forge/tree/main/examples/basic)**

Teach the robot to walk forward. This is the one from the [Quick Start](quick_start.md).

<span class="gf-example__more">Read along with: [Reward](managers/reward.md), [Observation](managers/observation.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/command_direction.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">2</span> **[Command direction](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction)**

Tell the robot which way to walk, and drive it with a gamepad.

<span class="gf-example__more">Read along with: [Command](managers/command.md), [Gamepad](gamepad.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/contacts.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">3</span> **[Contacts](https://github.com/jgillick/genesis-forge/tree/main/examples/contacts)**

Track foot contacts, and reward the robot for taking longer steps.

<span class="gf-example__more">Read along with: [Contact](managers/contact.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/domain_randomization.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">4</span> **[Domain randomization](https://github.com/jgillick/genesis-forge/tree/main/examples/domain_randomization)**

Add noise and random pushes, so the policy is robust enough for a real robot.

<span class="gf-example__more">Read along with: [Event](managers/event.md), [Sim to Real](sim_to_real.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/rough_terrain.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">5</span> **[Rough terrain](https://github.com/jgillick/genesis-forge/tree/main/examples/rough_terrain)**

Walk on uneven ground.

<span class="gf-example__more">Read along with: [Terrain](managers/terrain.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/terrain_curriculum.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">6</span> **[Terrain curriculum](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum)**

Start on flat ground, and move each robot to rougher terrain as it improves.

<span class="gf-example__more">Read along with: [Curriculum](curriculum.md), [Terrain](managers/terrain.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/gait_trainer.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">7</span> **[Gait trainer](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer)**

Teach different gaits with a custom command manager. This one is more advanced.

<span class="gf-example__more">Read along with: [Command](managers/command.md)</span>

</div>
</div>

</div>

## Wheeled robots, and onto real hardware

These examples train robots you can build, and the first one goes all the way to a real robot.

<div class="gf-examples" markdown>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/wheeled_robot.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">1</span> **[Wheeled robot](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot)**

Drive a four-wheeled car in a commanded direction, then deploy the policy to the real car on a Raspberry Pi.

<span class="gf-example__more">Read along with: [Action](managers/action.md), [Deploy to Robot](deployment.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/wheeled_robot_navigation.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">2</span> **[Navigation](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot_navigation)**

Drive to a goal pose while avoiding obstacles, using a range sensor.

<span class="gf-example__more">Read along with: [Command](managers/command.md), [Sensors](sensors.md)</span>

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/wheeled_balance.webm"></video>
<div class="gf-example__body" markdown>

<span class="gf-example__step">3</span> **[Two-wheeled balance](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance)**

Balance [Puck](https://github.com/t413/Puck), an open-source robot, on two wheels with torque control.

<span class="gf-example__more">Read along with: [Action](managers/action.md), [Event](managers/event.md)</span>

</div>
</div>

</div>

## Advanced examples

These stand on their own, so try them in any order.

<div class="gf-examples" markdown>

<div class="gf-example" markdown>
<img src="../media/examples/multi_agent_rl.svg" alt="A robot seen from above, with each leg controlled by its own agent">
<div class="gf-example__body" markdown>

**[Multi-agent RL](https://github.com/jgillick/genesis-forge/tree/main/examples/multi_agent_rl)**

One agent for each leg, learning to walk together.

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/berkeley_humanoid.webm"></video>
<div class="gf-example__body" markdown>

**[Humanoid locomotion](https://github.com/jgillick/genesis-forge/tree/main/examples/berkeley_humanoid)**

Teach the Berkeley Humanoid robot to walk.

</div>
</div>

<div class="gf-example" markdown>
<video autoplay muted loop playsinline src="../media/examples/stand_up.webm"></video>
<div class="gf-example__body" markdown>

**[Stand up](https://github.com/jgillick/genesis-forge/tree/main/examples/stand_up)**

The Go2 learns to stand up from the ground.

</div>
</div>

</div>

## Next steps

- Read [How It Works](index.md) to see what happens in each training step
- Learn how [managers](environment.md) are configured
- Look up the details of each [manager](managers/index.md)
