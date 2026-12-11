# Reproducible Test Environments

Use DogTagV2 for the V2 scene configuration, in Steering mode. No separate projects or Python changes
are required. Custom remains the default and preserves the original Rules configuration.

## Merged Scenes

- `Scenes/DogTag.unity` includes the minecart update (`7e3a66b`). All scenes support bite.
  Custom keeps saved terrain flags, but never shows carts or rails.
- `Scenes/DogTagV2.unity` preserves the V2 scene settings and central platform layout.
- Both scenes use the same movement physics, stamina, observations and test-profile code.
  The first four named profiles retain their original layouts. Gate (formerly Andrew, ID 5)
  always has a side bridge, four mud patches and the central pushable gate/divider.
- Custom can toggle `gateLayout` in Rules (Python parameter `gate_layout`).
  Mud and platform flags still apply. Gate terrain also supplies Joints ground contacts
  and horizontal mud drag. Switching/restarting a case resets the gate to its closed pose.
  Older serialized `andrewLayout` values migrate automatically. The old Python parameter
  `andrew_layout` is accepted as an alias; `gate_layout` takes precedence if both are supplied.
- The scripted NavMesh excludes the movable gate leaf; dogs can push it physically.
  Sensor rays and tag line-of-sight include the leaf at its current position.
- Only Rail Yards (ID 6) has carts, tracks and the newer centered bridge, without the
  old central divider or mud. Map selection alone controls carts and rails.
- Bite is always present, with no capability toggle. Steering uses 38/4 observations/actions
  (45/4 with terrain sensing); Joints uses 73/22 in every map. Without a nearby grippable object,
  bite does nothing and `biting_crate` is zero. The existing Python layout matches the base
  38/4 and 73/22 formats; extended terrain sensing still needs matching Python support.

## Profiles

| Test Environment | Obstacles | Mud | Platform |
| --- | --- | --- | --- |
| Empty | 0 | off | off |
| Obstacles | Test Obstacle Count | off | off |
| Mud | Test Obstacle Count | on | off |
| Platform | Test Obstacle Count | on | on |
| Gate | Test Obstacle Count | four patches | side bridge + pushable gate/divider |
| Rail Yards | Test Obstacle Count | off | center bridge + minecarts and tracks |
| Closed Yards | Test Obstacle Count | off | a fenced room per corner; top and bottom tracks enter the rooms beside them through each room's only doorway, just wider than the minecart, which closes it; bridges level with the fence tops (curbed sides) join the left rooms and the right rooms; minecarts move only when bitten |

The first four stages are cumulative; Gate and Rail Yards are separate layouts. All six named
profiles use the same deterministic seed/reset rules. Arena size, time limit, speed advantage, stamina, rewards,
capture range, controllers, and observation format are not changed by a profile.
Profile choices do not overwrite the saved Custom Rules object.

## Editor And Game

1. Stop Play and select DogTag Environment.
2. Set Test Environment, Test Seed (default 42), Test Obstacle Count (default 4), and
   Test Chaser (first/second Dogs entry).
3. Use DogTag > Rebuild Preview. Named profiles show the same starting poses as Play.
4. Press Play. The HUD shows the actual profile and seed. The six mode buttons switch
   profiles, and Replay Case restarts the same case. Switching interrupts the old episode
   before resetting. These controls are disabled while a Python trainer is connected.
5. Choose Custom in the Inspector to return to free-form terrain settings.

Named profiles reseed every episode, including automatic episode endings. The same mode,
seed, arena index, and other settings reproduce obstacle type/position/rotation/scale,
spawn positions/headings, and the selected starting chaser. Changing the seed creates a
different case. Switching back restores the original case. Scores clear on mode/case seed
changes; replaying a case keeps its running score.

This guarantees deterministic generation, NOT bit-identical physics trajectories, outcomes,
or input timing across machines. Different modes can require different safe spawn positions
even with the same seed. Crowded Custom configurations may place fewer obstacles than requested.

## Algorithm Handoff

Unity environment parameter overrides are available without changes to Python files:

- test_environment: 0 Custom, 1 Empty, 2 Obstacles, 3 Mud, 4 Platform, 5 Gate, 6 Rail Yards,
  7 Closed Yards (`Scenes/DogTagClosedYards.unity` opens with it selected).
- test_seed: explicit case seed. Otherwise Python reset's existing seed parameter is used;
  without either parameter, the Inspector Test Seed is used.
- test_chaser: 0 first dog, 1 second dog.

Named profiles enforce their feature flags and obstacle count after ordinary rule overrides;
use Custom to combine arbitrary terrain flags. Test Obstacle Count is configured in Unity.
Named tests require Steering. Existing observation formats remain opt-in as before: this
feature does not enable terrain observations or train any model. A curriculum, random mode
selection, train/test seed splits, and multi-layout evaluation remain training-team choices.

## Verification

DogTag > Check Test Environments checks profiles, preview/runtime consistency, repeated
resets, seed changes/restoration, role selection, and switching without overwriting Custom.
The tests use an additive disposable scene, not the user's scene.
