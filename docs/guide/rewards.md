# Designing Rewards

The [Reward Manager](managers/reward.md) page covers how to configure rewards. This page is about deciding what they should be, which is where most of your tuning time will go.

Every experiment here is a real training run of the [basic example](https://github.com/jgillick/genesis-forge/tree/main/examples/basic) from the [Quick Start](quick_start.md), with one thing changed. You can repeat any of them in about five minutes.

## Start with the goal

Write down what you want the robot to do, in one sentence. For the Go2 example it's: walk forward at 0.5 m/s.

That sentence is your first reward:

```python
"target_linear_velocity": {
    "weight": 1.0,
    "fn": rewards.command_tracking_lin_vel(
        command=self.target_linear_velocity,
        entity=self.robot,
    ),
},
```

What happens if this is the only reward? I deleted the other four and trained it:

<div style="display: flex; gap: 0.5em;">
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/rewards_goal_only.webm" style="width: 100%;"></video>
<figcaption>Only the velocity reward</figcaption>
</figure>
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/quickstart_normal.webm" style="width: 100%;"></video>
<figcaption>All five rewards</figcaption>
</figure>
</div>

The robot learned to move forward at the target speed. It also bounds along with its body pitching up and down, because nothing told it not to.

Two things to take from this:

- **One reward for the goal is enough to get the robot moving.** It worked out how to use twelve leg joints on its own.
- **The score can't tell you the walk is bad.** The bounding robot finished with a mean reward of 20.25, which is higher than the 19.57 from the full example. The score only knows about the rewards you gave it, so watch the videos too.

## Then add what it shouldn't do

The other four rewards in the example are penalties. Each one is there because of something the robot did that you didn't want:

| Penalty                    | The problem it fixes                         |
| -------------------------- | -------------------------------------------- |
| `height_target`            | The body sags, or crawls along the ground    |
| `linear_velocity_penalty`  | The body bounces up and down                 |
| `angular_velocity_penalty` | The body pitches and rolls                   |
| `action_rate`              | The motors jitter back and forth             |

None of these say how to walk. They describe what a good walk doesn't look like, and the robot is still free to find any gait that avoids them.

This is a good way to build up your own environment. Start with the goal, train, and watch the video. When the robot does something you don't like, add one penalty for that one thing, and train again.

## Reward the goal, not the motion

When you can picture how the robot should move, it's tempting to write that picture into the rewards: keep the legs in this pose, lift this foot, then that one. This is the most common mistake I see from people who are new to RL.

To compare the two, I trained the robot to walk low to the ground, both ways.

The first way is the one from the [Quick Start](quick_start.md#change-something). It describes the goal, which is a body height of 0.18 meters:

```python
"height_target": {
    "weight": -50.0,
    "fn": rewards.base_height(target_height=0.18),
},
```

The second way describes the motion. I worked out the joint angles that put the body at 0.18 meters, and replaced the height reward with a penalty for the legs being away from that pose:

```python
def crouch_pose(env):
    """Penalize the joints for being away from a crouched pose"""
    names = self.actuator_manager.dofs_names
    target = torch.tensor(
        [1.15 if "thigh" in n else -2.3 if "calf" in n else 0.0 for n in names],
        device=gs.device,
    )
    position = self.actuator_manager.get_dofs_position()
    return torch.sum(torch.abs(position - target), dim=1)
```

```python
"crouch_pose": {
    "weight": -0.2,
    "fn": crouch_pose,
},
```

<div style="display: flex; gap: 0.5em;">
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/quickstart_crouch.webm" style="width: 100%;"></video>
<figcaption>Rewarding the height</figcaption>
</figure>
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/rewards_crouch_pose.webm" style="width: 100%;"></video>
<figcaption>Rewarding the leg pose</figcaption>
</figure>
</div>

|                                    | Rewarding the height | Rewarding the leg pose |
| ---------------------------------- | -------------------- | ---------------------- |
| How far the body is from 0.18 m    | About 2 cm           | About 6 cm             |
| `Rewards / target_linear_velocity` | 0.98                 | 0.89                   |
| Average episode                    | The full 20 seconds  | 8 seconds, then it falls over |

The pose version took more work and gave a worse robot. It doesn't get as low, it's slower, and it falls over.

The problem is that a pose says where the legs should be all the time, and walking means moving them. Every step the robot takes costs it points, so it's always trading one reward against the other. I also tried a stronger weight of -0.5 to pull it closer to the pose, and that robot never learned to walk at all.

The height reward doesn't have this problem. It only cares where the body is, and the legs are free to do whatever gets it there.

When you catch yourself describing a motion, ask what the motion is _for_, and reward that:

| Instead of                  | Ask what it's for        | And reward that                                   |
| --------------------------- | ------------------------ | ------------------------------------------------- |
| Keep the legs in this pose  | So the body stays low    | Hold the body at a target height                  |
| Move the legs in this order | So the walk is smooth    | Penalize the body bouncing, pitching and rolling  |
| Move the joints slowly      | So the motors don't wear | Penalize jittery actions                          |

### When a nudge is fair

Sometimes the robot settles on a motion that scores well and is still wrong, like shuffling its feet in tiny steps. A small reward that points it in a better direction is fine, as long as it's still about an outcome.

The [contacts example](https://github.com/jgillick/genesis-forge/tree/main/examples/contacts) does this. It rewards each foot for staying in the air longer between steps, and only while the robot is commanded to move:

```python
"foot_air_time": {
    "weight": 1.0,
    "fn": rewards.feet_air_time(
        contact_manager=self.foot_contact_manager,
        time_threshold=0.5,
    ),
    "when": self.velocity_command.when_moving(threshold=0.1),
},
```

This doesn't say which foot to lift, or when. It only says that longer steps are better than shorter ones.

A pose penalty can be a fair nudge too, when it's small. The [rough terrain example](https://github.com/jgillick/genesis-forge/tree/main/examples/rough_terrain) penalizes the legs for being away from the standing pose (`rewards.dof_similar_to_default`), at a weight of -0.1. At that size it pulls the legs back toward a natural stance without getting in the way of walking.

Some joints need to stay closer to that pose than others. A humanoid should keep its waist straight, but its knees have to bend. Set `joint_names` to only penalize the joints you list:

```python
"waist_posture": {
    "weight": -1.0,
    "fn": rewards.dof_similar_to_default(
        actuator_manager=self.actuator_manager,
        joint_names=["waist_.*"],
    ),
},
```

## Keep the penalties small

A penalty should shape how the robot reaches the goal. It should never be worth more than the goal itself.

I changed one weight in the example, the `action_rate` penalty, from -0.01 to -1.0:

```
               Mean reward: 0.04
       Mean episode length: 34.59
  Terminations / fall_over: 0.0276
Rewards / target_linear_velocity: 0.8330
           Rewards / action_rate: -0.5355
```

<video autoplay="" muted="" loop="" playsinline="" src="../media/rewards_fall_over.webm" style="width: 100%; max-width: 480px;"></video>

The robot never learned to walk. Early in training the penalty was so large that the mean reward dropped to -70, and the fastest way to stop losing points was to end the episode. By iteration 50 the robots were falling over in a fifth of a second, and they were still falling over when training ended.

!!! warning "Watch for a negative total"

    If the rewards add up to a negative number on most steps, the robot scores higher by ending the episode early. Short episodes and a climbing `Terminations / fall_over` chart are the sign of it.

There are a few ways out:

- Lower the penalty weights. This is usually the right fix.
- Add a reward for staying alive, with `rewards.is_alive()`.
- Add a penalty for failing, with `rewards.terminated()` and a large negative weight. The rough terrain example uses -100.

## Read the numbers

On every pass through the training loop, the reward manager multiplies each reward by its weight and by the time that passed (0.02 seconds in the example). So a weight is the points the robot earns per second. The charts in tensorboard, and the status report in your terminal, show each reward the same way: its average per second, with the weight already applied.

This means you can compare them directly. Here's the end of a normal run of the example:

```
       Rewards / target_linear_velocity: 0.9911
                Rewards / height_target: -0.0027
      Rewards / linear_velocity_penalty: -0.0066
     Rewards / angular_velocity_penalty: -0.0068
                  Rewards / action_rate: -0.0307
```

The robot earns about 0.99 points a second for walking, and loses about 0.05 to the penalties. Over a 20 second episode that adds up to the mean reward:

```
0.9911 - 0.0027 - 0.0066 - 0.0068 - 0.0307 = 0.9443 points per second
0.9443 x 20 seconds = 18.9
```

The report said 19.57. It's a rough match, since the averages are taken a little differently.

When you look at these numbers, ask:

- **Is the goal reward the biggest one?** If a penalty is larger than the goal, the robot is working for the penalty.
- **Is a reward stuck near zero?** It's either already solved, or its weight is too small for the robot to notice.
- **Did one reward go up while another went down?** They're fighting each other, and the weights decide which one wins.

!!! note "Weights are relative"

    The `height_target` weight is -50 and the `action_rate` weight is -0.01, and yet `action_rate` costs the robot ten times more. The weight has to make up for the size of the number the function returns. A height error of 1 cm is 0.0001 when it's squared, so it needs a big weight to matter at all.

## Change one thing at a time

You can't step through a policy in a debugger, so the way to learn what a reward does is to change it and compare.

- Give each run its own name, like `uv run ./train.py -e go2-less-jitter`, so tensorboard shows the runs side by side.
- Change one reward or one weight per run. If you change three things and the robot gets worse, you won't know which one did it.
- When a weight needs to change, try doubling it or cutting it in half. Small adjustments get lost in the difference between one run and the next.
- Use both the charts and the [videos](recording.md). The charts tell you whether training is going well, and the videos tell you what the robot is doing to get its score.

## Common problems

| What you see                                   | What to try                                                                                                    |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| The robot falls over right away, every episode | The rewards probably add up to a negative number. See [Keep the penalties small](#keep-the-penalties-small).  |
| The robot stands still                         | Moving costs more than it earns. Lower the penalties, or raise the weight of the goal.                         |
| The score is high, but the motion looks wrong  | Something you care about isn't in the rewards. Add one penalty for what you see in the video.                  |
| The motors jitter                              | Raise the `action_rate` penalty a little at a time.                                                            |
| One reward never improves                      | Its weight is too small next to the others, or another reward is working against it.                           |
| Nothing improves at all                        | Train for longer first (`-i 300`). Then check that the policy can sense what it needs, in your observations.   |

## Next steps

- See every option for configuring rewards on the [Reward Manager](managers/reward.md) page
- Start with an easy task and make it harder with a [Curriculum](curriculum.md)
- Browse the [built-in reward functions](../api/mdp/rewards.md)
- See rewards for following commands and using contact sensors in the [Examples](examples.md)
