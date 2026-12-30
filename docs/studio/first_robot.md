# Your First Robot in the Studio

In this guide you'll train a Go2 robot dog to walk, watch it learn, and then change one number to get a very different walk. You won't write any code, and you don't need to know reinforcement learning yet.

If you'd rather work in Python, the [Quick Start](../guide/quick_start.md) does the same with code.

## Install the studio

On a Mac with Apple silicon, or on Linux:

```bash
curl -LsSf https://docs.genesisforge.io/en/latest/install.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://docs.genesisforge.io/en/latest/install.ps1 | iex
```

When it's done, it asks if you want to open the studio. You can also open it from your apps, or with `gf-studio` in a terminal.

If you'd rather install the studio with pip, see [Install and start](guide.md#install-and-start).

## Pick a workspace

The studio keeps your environments and training runs in a folder called the workspace. Click **Choose a folder…** and make a new, empty one.

## Start from the example

The studio then asks you to start your first experiment. An experiment is the environment you train: the robot, what it can sense and control, and what it's rewarded for.

1. Name it `go2-walk`.
2. Under **Start from**, choose **Go2 Walking**.
3. Click **Create**.

![The studio's builder, with the Go2 robot](../media/studio/builder.jpg)

Your robot is on the right, and the parts of its environment are down the left. This is how your robot learns: it gets observations, picks its actions, and gets a reward for what happened. Click **Rewards** to see what the robot will learn from. Much like training a dog with treats, a reward with a positive weight encourages a behavior, and one with a negative weight discourages it:

| Reward                       | Weight | What it does                                        |
| ---------------------------- | ------ | --------------------------------------------------- |
| `command_linear_velocity`    | 1.0    | Walk at the speed and in the direction it's told to |
| `commanded_angular_velocity` | 0.5    | Turn as fast as it's told to                        |
| `height_target`              | -50    | Keep its body 0.3 meters off the ground             |
| `linear_velocity_penalty`    | -2.0   | Don't bounce up and down                            |
| `angular_velocity_penalty`   | -0.05  | Don't rock from side to side                        |
| `action_rate`                | -0.01  | Move smoothly                                       |

None of these say how to move the legs, so the robot has to work that out by trying things.

## Train it

Choose **Train** at the top right, then **Start run**. This trains 4096 robots at the same time, for 350 iterations.

If you don't have a GPU, set **Device** to **CPU** and lower **Environments** to 1024. If you run out of memory, lower **Environments** more.

It takes a minute or so to build the environment before the first iteration. After that, the studio shows about how long the run has left.

## Watch it learn

![A training run](../media/studio/run.jpg)

- **Mean reward** is the robot's total score for an episode, averaged across all the robots. It goes up as they do more of what you asked for.
- **Mean episode length** is how long they last before an episode ends. It jumps up once they stop falling over.
- **Latest video** shows what the robots are doing. There's a new one every 25 iterations, so you can watch the walk improve.

The robots are told to go in a new direction every few seconds, so don't expect them to walk in a straight line.

## Change something

Next, let's see what happens when you ask the robot to keep its body lower. Go back to **Build**:

1. Open **Rewards**, then click `height_target`.
2. Change **Target height** from 0.3 to 0.18.
3. Click **Save**.

Train it again, and compare the new video to the one from your first run. The robot now walks in a crouch.

Both runs are at the top of the **Runs** view. Open the first one and expand **Trained with** to see what you've changed in the experiment since.

## Next steps

- Swap in [your own robot](guide.md#pick-a-robot), and [pose it](guide.md#pose-it).
- Add [more rewards](guide.md#add-rewards-observations-and-terminations), or [write your own](guide.md#write-your-own).
- Read [Designing Rewards](../guide/rewards.md) to learn how to choose and tune them.
- Ask [an AI assistant](guide.md#work-with-an-ai-assistant) to help with your environment.
- Have a robot? [Deploy your policy to it](guide.md#deploy-to-a-robot).
- New to reinforcement learning? [How It Works](../guide/index.md) explains what happens in each training step.

Happy training! 🚀
