# Contact Manager

The Contact Manager tracks contacts between your robot and the world around it. Use it to detect foot steps and collisions, and to build rewards and terminations from them.

You can see a full example using the contact manager in [examples/contacts](https://github.com/jgillick/genesis-forge/tree/main/examples/contacts).

## Basic usage

```python
from genesis_forge.managers import ContactManager

class MyEnv(ManagedEnvironment):
    def config(self):
        # Detect the body hitting the ground
        self.contact_manager = ContactManager(
            self,
            entity=self.robot,
            link_names=["body"],
            with_entity=self.terrain,
        )

        # Terminate when the body touches the floor with more than 10N
        TerminationManager(
            self,
            logging_enabled=True,
            term_cfg={
                "body_contact": {
                    "fn": terminations.contact_force(
                        threshold=10.0,
                        contact_manager=self.contact_manager,
                    ),
                },
            },
        )
```

## Foot air-time rewards

To encourage your robot to take longer steps, use air time tracking and rewards:

```python
self.foot_contact_manager = ContactManager(
    self,
    link_names=[".*_foot"],
    track_air_time=True, # Whether to track the air/contact time of the links
    air_time_contact_threshold=5.0, # How much contact force is considered a step
)

RewardManager(
    self,
    logging_enabled=True,
    cfg={
        "foot_air_time": {
            "weight": 1.0,
            "fn": rewards.feet_air_time(
                time_threshold=0.5, # Target air-time, in seconds
                contact_manager=self.foot_contact_manager,
            ),
            # Only reward steps while the robot is commanded to move
            "when": self.velocity_command.when_moving(),
        },
    }
)
```

## Self-contacts

Penalize or terminate on the robot hitting itself.

```python
class MyEnv(ManagedEnvironment):

    def config(self):
        # Detect the body links colliding with other body links
        self.contact_manager = ContactManager(
            self,
            entity=self.robot,
            with_entity=self.robot,
        )

        RewardManager(
            self,
            cfg={
                "self_contact": {
                    "weight": -1.0,
                    "fn": rewards.contact_force(
                        threshold=1.0, # Only collisions that are above 1.0N
                        contact_manager=self.contact_manager,
                    ),
                },
            },
        )
```

## Obstacle collisions

`with_entity` also accepts a list, which is how you detect a robot hitting any one of several obstacles.

A robot that's driving around is always touching the ground, so you can't detect a collision by checking if anything is touching the robot. By only checking against the obstacles, you can track every link of the robot, including the ones that touch the ground. Clipping an obstacle with a wheel then counts the same as hitting it head-on.

```python
class MyEnv(ManagedEnvironment):

    def config(self):
        self.collision_manager = ContactManager(
            self,
            entity=self.robot,
            with_entity=self.obstacles,  # a list of entities
        )

        TerminationManager(
            self,
            term_cfg={
                "collision": {
                    "fn": terminations.has_contact(
                        contact_manager=self.collision_manager,
                    ),
                },
            },
        )
```

Leaving `link_names` unset tracks all of the entity's links.

See [examples/wheeled_robot_navigation](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot_navigation) for this in a full environment.

## Contact visualization

<video autoplay="" muted="" loop="" playsinline="" controls="" src="../../media/contacts_debug.webm" width="100%"></video>

<p align="center">
<em>Foot contacts are marked in red</em>
</p>

To visualize which contacts are being registered, you can enable debugging, with the `debug_visualizer` param, and red spheres will appear where the contacts happen.

```python
self.contact_manager = ContactManager(
    self,
    entity=self.robot,
    link_names=["body"],
    with_entity=self.terrain,
    debug_visualizer=True,
)
```

!!! note "Recording with a camera"

    The debug spheres will always appear in the interactive viewer, but a camera will only render them if it was created with `debug=True`:

    ```python
    self.camera = self.scene.add_camera(
        pos=(-2.5, -1.5, 1.0),
        lookat=(0.0, 0.0, 0.3),
        debug=True,  # <~ show the debug visuals
    )
    ```

!!! warning "Caution"

    This can slow down the simulation since the debug spheres need to be calculated and rendered for each environment on every step.

    To keep it fast, only render a few environments by setting `rendered_envs_idx` on your scene:

    ```python
    self.scene = gs.Scene(
        vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),  # <~ only the first environment
        # ...
    )
    ```

## Next steps

- See foot contacts used in a full environment in the [contacts example](https://github.com/jgillick/genesis-forge/tree/main/examples/contacts)
- End episodes on a collision with the [Termination Manager](termination.md)
- Learn when a foot air time reward is a fair nudge in [Designing Rewards](../rewards.md#when-a-nudge-is-fair)
