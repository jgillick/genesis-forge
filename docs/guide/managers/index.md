# Manager Overview

Each manager handles a specific aspect of your RL environment, making your code more modular and maintainable.

## Why Use Managers?

Traditional RL environment code often becomes a monolithic mess as features are added. Genesis Forge's manager architecture provides:

1. **Separation of Concerns**: Each manager handles one specific area of your program
2. **Reusability**: Managers can be shared across environments
3. **Configurability**: Easy to modify behavior through configuration
4. **Logging**: Automatic tensorboard logging support
5. **Less Boilerplate**: Common patterns are handled for you

## Basic Example

When your environment class inherits from `ManagedEnvironment`, managers are automatically coordinated throughout your environment's build/step/reset lifecycles.

```python
from genesis_forge import ManagedEnvironment

class MyEnv(ManagedEnvironment):
    def __init__(self, ...):
        super().__init__(...)
        # Build your scene here

    def config(self):
        """Configure all managers here"""
        self.actuators = ActuatorManager(self, ...)
        PositionActionManager(self, ...)
        RewardManager(self, ...)
        TerminationManager(self, ...)
        ObservationManager(self, ...)
```

## Manager Lifecycle

All managers follow a consistent lifecycle:

1. **Build**: Called before the very first step to initialize manager and its buffers.
2. **Step**: Called at each environment step
3. **Reset**: Called when environments reset

## Where to start

You don't need every manager to train a robot. Start with the basics, and add the others when your robot needs them.

**The basics.** Nearly every environment uses these:

- [Entity](entity.md) - Reset your robot at the start of each episode
- [Actuator](actuator.md) - Configure your robot's joints
- [Action](action.md) - Turn the policy's output into joint commands
- [Observation](observation.md) - Define what the policy can sense
- [Reward](reward.md) - Tell the robot what you want it to do
- [Termination](termination.md) - Decide when an episode ends

**Commands and sensing.** Add these to direct your robot and sense the world around it:

- [Command](command.md) - Give your robot a velocity, a goal, or a pose to follow
- [Contact](contact.md) - Detect foot steps and collisions
- [Terrain](terrain.md) - Train on rough ground

**Robustness and logging.** Add these to get ready for a real robot:

- [Event](event.md) - Push your robot around during training
- [Monitor](monitor.md) - Log values like motor power and torque
